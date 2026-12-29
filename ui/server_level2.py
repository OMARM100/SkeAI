"""Local browser interface for SkeAI Level 2, including safe local corpus fine-tuning."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.skeai.level2.chat import SkeAIConversation
from src.skeai.level2.tokenizer import HybridTokenizer
from src.skeai.level2.transformer import TinyTransformerLM


UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
DEFAULT_CHECKPOINT = ROOT / "models" / "level2_transformer.json"
DEFAULT_TOKENIZER = ROOT / "models" / "level2_tokenizer.json"
DEFAULT_MEMORY = ROOT / "models" / "conversation_memory.json"
UPLOAD_DIR = ROOT / "data" / "uploads"
UPLOADED_CORPUS = UPLOAD_DIR / "web_uploaded_corpus.txt"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class SkeAILevel2Service:
    def __init__(
        self,
        checkpoint: Path,
        tokenizer_path: Path,
        memory_path: Path,
    ) -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Level 2 checkpoint not found: {checkpoint}\n"
                "Train Level 2 first or pass --checkpoint."
            )
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Level 2 tokenizer not found: {tokenizer_path}\n"
                "Train Level 2 first or pass --tokenizer."
            )

        self.checkpoint = checkpoint
        self.tokenizer_path = tokenizer_path
        self.memory_path = memory_path
        self.lock = threading.RLock()
        self.training_state_lock = threading.Lock()
        self.uploaded_name: str | None = UPLOADED_CORPUS.name if UPLOADED_CORPUS.is_file() else None
        self.training_state: dict[str, Any] = {
            "running": False,
            "finished": False,
            "success": False,
            "message": "لا يوجد تدريب جارٍ.",
            "output": "",
        }
        self._load_model()

    def _load_model(self) -> None:
        model = TinyTransformerLM.load_checkpoint(self.checkpoint)
        tokenizer = HybridTokenizer.load(self.tokenizer_path)
        if model.vocab_size != tokenizer.vocab_size:
            raise ValueError("Checkpoint and tokenizer vocabulary sizes do not match.")
        conversation = SkeAIConversation(
            model,
            tokenizer,
            memory_path=self.memory_path,
            max_history_turns=5,
        )
        self.model = model
        self.tokenizer = tokenizer
        self.conversation = conversation

    def status(self) -> dict[str, Any]:
        with self.lock:
            payload = {
                "ok": True,
                "model_type": "level2_transformer",
                "checkpoint": str(self.checkpoint),
                "tokenizer": str(self.tokenizer_path),
                "memory": str(self.memory_path),
                "vocabulary_size": self.tokenizer.vocab_size,
                "context_length": self.model.config.context_length,
                "d_model": self.model.config.d_model,
                "heads": self.model.config.n_heads,
                "layers": self.model.config.n_layers,
                "parameter_count": self.model.parameter_count(),
                "conversation_turns": len(self.conversation.memory.turns),
                "remembered_facts": self.conversation.memory.facts,
                "self_model": self.conversation.memory.state.self_model,
                "conversation_topic": self.conversation.memory.state.conversation_topic,
                "current_goal": self.conversation.memory.state.current_goal,
                "experience_count": len(self.conversation.memory.state.experiences),
            }
        payload["training"] = self.training_status()
        payload["uploaded_corpus"] = self.uploaded_name
        return payload

    def training_status(self) -> dict[str, Any]:
        with self.training_state_lock:
            return dict(self.training_state)

    def upload_corpus(self, filename: str, content: str) -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name or Path(safe_name).suffix.lower() != ".txt":
            raise ValueError("ارفع ملف نصي بامتداد .txt فقط.")
        if not isinstance(content, str):
            raise ValueError("محتوى الملف غير صالح.")
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_UPLOAD_BYTES:
            raise ValueError("حجم الملف يتجاوز الحد المسموح وهو 5 MB.")
        if len(content.strip()) < 256:
            raise ValueError("الملف قصير جدًا. أضف 256 حرفًا على الأقل.")
        if "\x00" in content:
            raise ValueError("الملف يحتوي على بيانات غير نصية.")

        with self.training_state_lock:
            if self.training_state["running"]:
                raise RuntimeError("لا يمكن تغيير البيانات أثناء التدريب.")
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        temporary = UPLOADED_CORPUS.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(UPLOADED_CORPUS)
        self.uploaded_name = safe_name
        return {
            "ok": True,
            "filename": safe_name,
            "characters": len(content),
            "bytes": len(encoded),
        }

    def start_training(self, epochs: int = 2) -> dict[str, Any]:
        if not 1 <= epochs <= 20:
            raise ValueError("عدد الدورات يجب أن يكون بين 1 و20.")
        if not UPLOADED_CORPUS.is_file():
            raise ValueError("ارفع ملف بيانات TXT أولًا.")
        with self.training_state_lock:
            if self.training_state["running"]:
                raise RuntimeError("يوجد تدريب قيد التشغيل بالفعل.")
            self.training_state = {
                "running": True,
                "finished": False,
                "success": False,
                "message": "بدأ تدريب النموذج على البيانات المضافة...",
                "output": "",
            }

        worker = threading.Thread(
            target=self._run_training,
            args=(epochs,),
            name="skeai-level2-training",
            daemon=True,
        )
        worker.start()
        return {"ok": True, "message": "بدأ التدريب."}

    def _run_training(self, epochs: int) -> None:
        command = [
            sys.executable,
            "-m",
            "training.train_uploaded",
            "--corpus",
            str(UPLOADED_CORPUS),
            "--epochs",
            str(epochs),
            "--checkpoint",
            str(self.checkpoint),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            output = (result.stdout or "") + (result.stderr or "")
            if result.returncode == 0:
                with self.lock:
                    self._load_model()
                success = True
                message = "اكتمل التدريب وتم تحميل النموذج المحدّث."
            else:
                success = False
                message = f"فشل التدريب (exit code {result.returncode})."
        except Exception as exc:  # pragma: no cover - process/runtime failures
            output = str(exc)
            success = False
            message = "حدث خطأ أثناء تشغيل التدريب."

        with self.training_state_lock:
            self.training_state = {
                "running": False,
                "finished": True,
                "success": success,
                "message": message,
                "output": output[-16000:],
            }

    def chat(
        self,
        message: str,
        *,
        max_new_tokens: int = 48,
        temperature: float = 0.75,
        top_k: int = 32,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 3,
    ) -> str:
        if max_new_tokens <= 0 or max_new_tokens > 256:
            raise ValueError("max_new_tokens must be between 1 and 256")
        if temperature < 0.0 or temperature > 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if top_k < 0 or top_k > self.tokenizer.vocab_size:
            raise ValueError("top_k must be between 0 and the vocabulary size")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be at least 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size cannot be negative")

        with self.lock:
            if self.training_status()["running"]:
                raise RuntimeError("المحادثة متوقفة مؤقتًا أثناء التدريب.")
            return self.conversation.chat(
                message,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                seed=1234,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

    def reset_conversation(self, *, clear_memory: bool = False) -> None:
        with self.lock:
            self.conversation.reset(clear_persistent_memory=clear_memory)


class RequestHandler(BaseHTTPRequestHandler):
    service: SkeAILevel2Service | None = None

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = 200,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self,
        payload: dict[str, Any],
        status: int = 200,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _read_json(self, max_bytes: int = 64 * 1024) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > max_bytes:
            raise ValueError("Request body is empty or too large")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            self._send_file("index.html", "text/html; charset=utf-8")
            return
        if self.path == "/style.css":
            self._send_file("style.css", "text/css; charset=utf-8")
            return
        if self.path == "/app.js":
            self._send_file("app.js", "application/javascript; charset=utf-8")
            return
        if self.path == "/api/status":
            assert self.service is not None
            self._send_json(self.service.status())
            return
        if self.path == "/api/training/status":
            assert self.service is not None
            self._send_json(self.service.training_status())
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        assert self.service is not None
        if self.path == "/api/chat":
            try:
                payload = self._read_json()
                response = self.service.chat(
                    payload.get("message", ""),
                    max_new_tokens=int(payload.get("max_new_tokens", 48)),
                    temperature=float(payload.get("temperature", 0.75)),
                    top_k=int(payload.get("top_k", 32)),
                    repetition_penalty=float(payload.get("repetition_penalty", 1.15)),
                    no_repeat_ngram_size=int(payload.get("no_repeat_ngram_size", 3)),
                )
                self._send_json({"response": response})
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # pragma: no cover
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if self.path == "/api/reset":
            try:
                payload = self._read_json()
                self.service.reset_conversation(
                    clear_memory=bool(payload.get("clear_memory", False)),
                )
                self._send_json({"ok": True})
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/dataset/upload":
            try:
                payload = self._read_json(MAX_UPLOAD_BYTES * 2 + 64 * 1024)
                result = self.service.upload_corpus(
                    str(payload.get("filename", "")),
                    payload.get("content", ""),
                )
                self._send_json(result)
            except (TypeError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/training/start":
            try:
                payload = self._read_json()
                result = self.service.start_training(
                    epochs=int(payload.get("epochs", 2)),
                )
                self._send_json(result, HTTPStatus.ACCEPTED)
            except (TypeError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def _send_file(self, filename: str, content_type: str) -> None:
        path = UI_DIR / filename
        if not path.is_file():
            self._send_json({"error": "UI file not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_bytes(path.read_bytes(), content_type)

    def log_message(self, format: str, *args: object) -> None:
        print(f"[SkeAI Level 2 UI] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the SkeAI Level 2 local web UI."
    )
    parser.add_argument("--host", default=os.environ.get("SKEAI_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SKEAI_PORT", "8080")))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ.get("SKEAI_LEVEL2_CHECKPOINT", str(DEFAULT_CHECKPOINT))),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(os.environ.get("SKEAI_LEVEL2_TOKENIZER", str(DEFAULT_TOKENIZER))),
    )
    parser.add_argument(
        "--memory",
        type=Path,
        default=Path(os.environ.get("SKEAI_MEMORY", str(DEFAULT_MEMORY))),
    )
    args = parser.parse_args()

    service = SkeAILevel2Service(
        args.checkpoint.resolve(),
        args.tokenizer.resolve(),
        args.memory.resolve(),
    )
    RequestHandler.service = service
    server = ThreadingHTTPServer((args.host, args.port), RequestHandler)

    print(f"SkeAI Level 2 UI: http://{args.host}:{args.port}")
    print(f"Checkpoint: {service.checkpoint}")
    print(f"Tokenizer: {service.tokenizer_path}")
    print(f"Memory: {service.memory_path}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SkeAI Level 2 UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
