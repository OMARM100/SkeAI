from __future__ import annotations

import json

import pytest

from src.skeai.dataset_store import DatasetStore


def test_stores_text_image_and_audio_with_metadata(tmp_path):
    store = DatasetStore(tmp_path)
    text = store.add("../training notes.txt", b"hello SkeAI", "text/plain")
    image = store.add("sample.PNG", b"fake-image-bytes", "image/png")
    audio = store.add("voice.wav", b"fake-audio-bytes", "audio/wav")

    assert text["filename"] == "training notes.txt"
    assert text["kind"] == "text"
    assert image["kind"] == "image"
    assert audio["kind"] == "audio"
    assert text["sha256"]
    assert store.list()[0]["id"] == audio["id"]
    assert (tmp_path / image["stored_name"]).read_bytes() == b"fake-image-bytes"


def test_unknown_extensions_are_preserved_as_other(tmp_path):
    store = DatasetStore(tmp_path)
    record = store.add("custom.datax", b"raw-data")

    assert record["kind"] == "other"
    assert (tmp_path / record["stored_name"]).read_bytes() == b"raw-data"


def test_rejects_empty_and_oversized_files(tmp_path):
    store = DatasetStore(tmp_path, max_file_bytes=4)

    with pytest.raises(ValueError, match="empty"):
        store.add("empty.txt", b"")

    with pytest.raises(ValueError, match="exceeds"):
        store.add("large.txt", b"12345")


def test_manifest_survives_store_restart(tmp_path):
    store = DatasetStore(tmp_path)
    first = store.add("records.jsonl", b'{"text":"one"}\n')
    restarted = DatasetStore(tmp_path)

    records = restarted.list()
    assert len(records) == 1
    assert records[0]["id"] == first["id"]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest[0]["filename"] == "records.jsonl"
