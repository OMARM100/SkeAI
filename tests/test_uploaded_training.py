from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from training import train_uploaded


class UploadedTrainingTests(unittest.TestCase):
    def test_uploaded_corpus_is_appended_and_existing_pipeline_is_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.txt"
            uploaded = root / "new_data.txt"
            base.write_text("base corpus", encoding="utf-8")
            uploaded.write_text("new corpus " * 40, encoding="utf-8")
            combined = root / "combined_training_corpus.txt"

            with patch.object(train_uploaded.train_level2, "TRAIN_CORPUS", base):
                with patch.object(train_uploaded.train_level2, "main") as train_main:
                    with patch.object(
                        sys,
                        "argv",
                        ["train_uploaded", "--corpus", str(uploaded), "--epochs", "3"],
                    ):
                        train_uploaded.main()
                        self.assertEqual(
                            train_uploaded.train_level2.TRAIN_CORPUS,
                            combined,
                        )
                        self.assertEqual(
                            sys.argv,
                            [
                                "train_level2",
                                "--epochs",
                                "3",
                                "--checkpoint",
                                str(train_uploaded.train_level2.DEFAULT_CHECKPOINT.resolve()),
                                "--resume",
                            ],
                        )
                        train_main.assert_called_once_with()

            self.assertEqual(
                combined.read_text(encoding="utf-8"),
                "base corpus\n\n" + uploaded.read_text(encoding="utf-8").strip(),
            )

    def test_rejects_too_small_uploaded_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            uploaded = Path(directory) / "small.txt"
            uploaded.write_text("short", encoding="utf-8")
            with (
                patch.object(
                    sys,
                    "argv",
                    ["train_uploaded", "--corpus", str(uploaded)],
                ),
                self.assertRaisesRegex(ValueError, "at least 256 characters"),
            ):
                train_uploaded.main()


if __name__ == "__main__":
    unittest.main()
