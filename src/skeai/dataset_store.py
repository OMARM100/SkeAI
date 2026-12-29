"""Local storage and metadata registry for user-provided training files."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


KIND_BY_EXTENSION = {
    ".txt": "text", ".md": "text", ".rst": "text", ".log": "text",
    ".csv": "tabular", ".tsv": "tabular",
    ".json": "structured", ".jsonl": "structured", ".ndjson": "structured",
    ".yaml": "structured", ".yml": "structured", ".xml": "structured",
    ".html": "text", ".htm": "text",
    ".pdf": "document", ".doc": "document", ".docx": "document",
    ".odt": "document", ".rtf": "document", ".pptx": "document",
    ".ppt": "document", ".xlsx": "tabular", ".xls": "tabular",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
    ".gif": "image", ".bmp": "image", ".tif": "image", ".tiff": "image",
    ".svg": "image", ".wav": "audio", ".mp3": "audio", ".m4a": "audio",
    ".ogg": "audio", ".flac": "audio", ".aac": "audio",
    ".mp4": "video", ".mov": "video", ".webm": "video", ".mkv": "video",
    ".avi": "video", ".zip": "archive", ".7z": "archive", ".tar": "archive",
    ".gz": "archive",
}


class DatasetStore:
    """Stores uploaded source files without executing or silently transforming them."""

    def __init__(self, root: str | Path, max_file_bytes: int = 128 * 1024 * 1024):
        self.root = Path(root).resolve()
        self.max_file_bytes = max_file_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest([])

    def _read_manifest(self) -> list[dict[str, Any]]:
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read dataset manifest: {exc}") from exc
        if not isinstance(payload, list):
            raise RuntimeError("Dataset manifest must contain a list.")
        return payload

    def _write_manifest(self, records: list[dict[str, Any]]) -> None:
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)

    @staticmethod
    def _safe_name(filename: str) -> str:
        name = Path(filename.replace("\\", "/")).name.strip()
        name = "".join(
            char for char in name
            if char.isalnum() or char in " ._-()[]"
        ).strip(" .")
        return name[:180] or "uploaded-file"

    def add(self, filename: str, content: bytes, content_type: str = "") -> dict[str, Any]:
        if not isinstance(content, bytes) or not content:
            raise ValueError("Uploaded file is empty.")
        if len(content) > self.max_file_bytes:
            raise ValueError(
                f"File exceeds the {self.max_file_bytes // (1024 * 1024)} MB limit."
            )
        safe_name = self._safe_name(filename)
        extension = Path(safe_name).suffix.lower()
        kind = KIND_BY_EXTENSION.get(extension, "other")
        dataset_id = uuid.uuid4().hex
        stored_name = f"{dataset_id}{extension[:16]}"
        destination = self.root / stored_name
        destination.write_bytes(content)
        record = {
            "id": dataset_id,
            "filename": safe_name,
            "stored_name": stored_name,
            "kind": kind,
            "extension": extension,
            "content_type": content_type or mimetypes.guess_type(safe_name)[0] or "application/octet-stream",
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "stored",
        }
        try:
            records = self._read_manifest()
            records.append(record)
            self._write_manifest(records)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        return record

    def list(self) -> list[dict[str, Any]]:
        return list(reversed(self._read_manifest()))


__all__ = ["DatasetStore", "KIND_BY_EXTENSION"]
