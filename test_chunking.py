
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

import chunking


def create_document(content, metadata=None):
    return Document(
        page_content=content,
        metadata=metadata or {"source": "sample.txt"}
    )


def test_fixed_size_chunking():
    documents = [create_document("A" * 500)]

    chunks = chunking.fixed_size_chunking(documents)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert chunks[0].metadata["source"] == "sample.txt"


def test_recursive_chunking():
    documents = [
        create_document("This is a sample sentence. " * 30)
    ]

    chunks = chunking.recursive_chunking(documents)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert chunks[0].metadata["source"] == "sample.txt"


def test_sentence_chunking():
    documents = [
        create_document(
            "This is sentence one. This is sentence two. "
            "This is sentence three."
        )
    ]

    chunks = chunking.sentence_chunking(documents)

    assert len(chunks) >= 1
    assert all(c.page_content.strip() for c in chunks)
    assert chunks[0].metadata["source"] == "sample.txt"


def test_long_sentence_chunking():
    documents = [create_document("A" * 550)]

    chunks = chunking.sentence_chunking(documents)

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)


def test_empty_documents():
    assert chunking.fixed_size_chunking([]) == []
    assert chunking.recursive_chunking([]) == []
    assert chunking.sentence_chunking([]) == []
    assert chunking.semantic_chunking([]) == []


def test_none_documents():
    with pytest.raises(ValueError):
        chunking.fixed_size_chunking(None)


def test_empty_document_content():
    documents = [create_document("   ")]

    with pytest.raises(ValueError):
        chunking.sentence_chunking(documents)


def test_semantic_chunking(monkeypatch):
    documents = [
        create_document("This is a semantic chunking test.")
    ]

    fake_embeddings = MagicMock()
    fake_splitter = MagicMock()

    expected_chunks = [
        create_document("This is a semantic chunking test.")
    ]

    fake_splitter.split_documents.return_value = expected_chunks

    monkeypatch.setattr(
        chunking,
        "HuggingFaceEmbeddings",
        MagicMock(return_value=fake_embeddings)
    )

    monkeypatch.setattr(
        chunking,
        "SemanticChunker",
        MagicMock(return_value=fake_splitter)
    )

    result = chunking.semantic_chunking(documents)

    assert result == expected_chunks
    fake_splitter.split_documents.assert_called_once_with(documents)
