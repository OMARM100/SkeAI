"""Fine-tune the existing Level 2 model with an uploaded UTF-8 text corpus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from training import train_level2


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune SkeAI Level 2 with an additional text corpus."
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=train_level2.DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    corpus = args.corpus.resolve()
    if not corpus.is_file():
        raise FileNotFoundError(f"Uploaded corpus not found: {corpus}")
    if corpus.suffix.lower() != ".txt":
        raise ValueError("Uploaded training corpus must be a .txt file.")
    if args.epochs < 1 or args.epochs > 20:
        raise ValueError("epochs must be between 1 and 20.")

    extra_text = corpus.read_text(encoding="utf-8").strip()
    if len(extra_text) < 256:
        raise ValueError("Uploaded corpus is too small; provide at least 256 characters.")

    original_corpus = train_level2.TRAIN_CORPUS.read_text(encoding="utf-8")
    combined_path = corpus.with_name("combined_training_corpus.txt")
    combined_path.write_text(
        original_corpus.rstrip() + "\n\n" + extra_text,
        encoding="utf-8",
    )
    train_level2.TRAIN_CORPUS = combined_path

    sys.argv = [
        "train_level2",
        "--epochs",
        str(args.epochs),
        "--checkpoint",
        str(args.checkpoint.resolve()),
        "--resume",
    ]
    train_level2.main()


if __name__ == "__main__":
    main()
