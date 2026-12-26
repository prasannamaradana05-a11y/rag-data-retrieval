
from unittest.mock import MagicMock

import pytest

import vector_store


def create_chunk(source, content="Sample document content"):
    chunk = MagicMock()
    chunk.page_content = content
    chunk.metadata = {"source": source}
    return chunk


def test_empty_chunks():
    with pytest.raises(ValueError, match="empty chunks"):
        vector_store.create_vector_store([])


def test_missing_source():
    chunk = MagicMock()
    chunk.metadata = {}

    with pytest.raises(ValueError):
        vector_store.create_vector_store([chunk])


def test_multiple_sources():
    chunks = [
        create_chunk("document1.txt"),
        create_chunk("document2.txt")
    ]

    with pytest.raises(ValueError, match="same valid source"):
        vector_store.create_vector_store(chunks)


def test_successful_storage(monkeypatch):
    chunks = [
        create_chunk("sample.txt"),
        create_chunk("sample.txt")
    ]

    fake_store = MagicMock()
    fake_store.get.return_value = {"ids": []}

    monkeypatch.setattr(
        vector_store,
        "HuggingFaceEmbeddings",
        MagicMock()
    )

    monkeypatch.setattr(
        vector_store,
        "Chroma",
        MagicMock(return_value=fake_store)
    )

    result = vector_store.create_vector_store(chunks)

    assert result == fake_store
    fake_store.add_documents.assert_called_once_with(chunks)


def test_existing_chunks_are_deleted(monkeypatch):
    chunks = [create_chunk("sample.txt")]

    fake_store = MagicMock()
    fake_store.get.return_value = {"ids": ["old1", "old2"]}

    monkeypatch.setattr(
        vector_store,
        "HuggingFaceEmbeddings",
        MagicMock()
    )

    monkeypatch.setattr(
        vector_store,
        "Chroma",
        MagicMock(return_value=fake_store)
    )

    vector_store.create_vector_store(chunks)

    fake_store.delete.assert_called_once_with(
        ids=["old1", "old2"]
    )

    fake_store.add_documents.assert_called_once_with(chunks)
