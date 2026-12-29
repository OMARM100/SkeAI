import json
import tempfile
import unittest
from pathlib import Path

from src.skeai.dataset_store import DatasetStore


class DatasetStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.store = DatasetStore(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_stores_text_image_and_audio_with_metadata(self) -> None:
        text = self.store.add("../training notes.txt", b"hello SkeAI", "text/plain")
        image = self.store.add("sample.PNG", b"fake-image-bytes", "image/png")
        audio = self.store.add("voice.wav", b"fake-audio-bytes", "audio/wav")

        self.assertEqual(text["filename"], "training notes.txt")
        self.assertEqual(text["kind"], "text")
        self.assertEqual(image["kind"], "image")
        self.assertEqual(audio["kind"], "audio")
        self.assertTrue(text["sha256"])
        self.assertEqual(self.store.list()[0]["id"], audio["id"])
        self.assertEqual(
            (self.root / image["stored_name"]).read_bytes(),
            b"fake-image-bytes",
        )

    def test_unknown_extensions_are_preserved_as_other(self) -> None:
        record = self.store.add("custom.datax", b"raw-data")
        self.assertEqual(record["kind"], "other")
        self.assertEqual(
            (self.root / record["stored_name"]).read_bytes(),
            b"raw-data",
        )

    def test_rejects_empty_and_oversized_files(self) -> None:
        limited = DatasetStore(self.root / "limited", max_file_bytes=4)
        with self.assertRaisesRegex(ValueError, "empty"):
            limited.add("empty.txt", b"")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            limited.add("large.txt", b"12345")

    def test_manifest_survives_store_restart(self) -> None:
        first = self.store.add("records.jsonl", b'{"text":"one"}\\n')
        restarted = DatasetStore(self.root)
        records = restarted.list()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], first["id"])
        manifest = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest[0]["filename"], "records.jsonl")


if __name__ == "__main__":
    unittest.main()
