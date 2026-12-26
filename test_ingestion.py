
from unittest.mock import MagicMock

import pytest

import ingestion


def test_empty_file_path():
    with pytest.raises(ValueError, match="cannot be empty"):
        ingestion.load_document("")


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        ingestion.load_document("missing_file.pdf")


def test_unsupported_format(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text("sample data")

    with pytest.raises(ValueError, match="Unsupported file format"):
        ingestion.load_document(str(file))


def test_txt_loading(tmp_path, monkeypatch):
    file = tmp_path / "sample.txt"
    file.write_text("Sample document content")

    fake_loader = MagicMock()
    fake_loader.load.return_value = [
        MagicMock(page_content="Sample document content")
    ]

    monkeypatch.setattr(
        ingestion,
        "TextLoader",
        MagicMock(return_value=fake_loader)
    )

    documents = ingestion.load_document(str(file))

    assert len(documents) == 1
    assert documents[0].page_content == "Sample document content"


def test_empty_extracted_document(tmp_path, monkeypatch):
    file = tmp_path / "empty.txt"
    file.write_text("")

    fake_loader = MagicMock()
    fake_loader.load.return_value = []

    monkeypatch.setattr(
        ingestion,
        "TextLoader",
        MagicMock(return_value=fake_loader)
    )

    with pytest.raises(ValueError, match="No content"):
        ingestion.load_document(str(file))

