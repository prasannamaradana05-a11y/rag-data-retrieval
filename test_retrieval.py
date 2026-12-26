import pytest
from langchain_core.documents import Document

from retrieval import retrieve_documents


class FakeVectorStore:
    def __init__(self):
        self.docs = [
            Document(
                page_content="Artificial intelligence uses machine learning.",
                metadata={"source": "ai.pdf", "page": 0}
            ),
            Document(
                page_content="Vector databases store embeddings.",
                metadata={"source": "vector.pdf", "page": 1}
            )
        ]
        self.last_filter = None

    def similarity_search(self, query, k=4, filter=None):
        self.last_filter = filter
        return self.docs[:k]

    def max_marginal_relevance_search(
        self, query, k=4, fetch_k=20, lambda_mult=0.5, filter=None
    ):
        self.last_filter = filter
        return self.docs[:k]

    def similarity_search_with_relevance_scores(self, query, k=4, filter=None):
        self.last_filter = filter
        return [(self.docs[0], 0.9), (self.docs[1], 0.2)]


def test_similarity_search():
    store = FakeVectorStore()
    results = retrieve_documents(
        store, "artificial intelligence", strategy="similarity"
    )
    assert len(results) == 2
    assert results[0].metadata["retrieval_strategy"] == "similarity"


def test_mmr_search():
    store = FakeVectorStore()
    results = retrieve_documents(
        store, "artificial intelligence", strategy="mmr"
    )
    assert len(results) == 2
    assert results[0].metadata["retrieval_strategy"] == "mmr"


def test_score_threshold():
    store = FakeVectorStore()
    results = retrieve_documents(
        store, "artificial intelligence",
        strategy="threshold", score_threshold=0.35
    )
    assert len(results) == 1
    assert results[0].page_content.startswith("Artificial intelligence")


def test_metadata_filter():
    store = FakeVectorStore()
    retrieve_documents(
        store, "artificial intelligence",
        strategy="metadata",
        metadata_filter={"source": "ai.pdf"}
    )
    assert store.last_filter == {"source": "ai.pdf"}


def test_invalid_query():
    with pytest.raises(ValueError):
        retrieve_documents(FakeVectorStore(), "", strategy="similarity")


def test_invalid_strategy():
    with pytest.raises(ValueError):
        retrieve_documents(FakeVectorStore(), "test query", strategy="unknown")


def test_invalid_metadata_filter():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(), "test query",
            metadata_filter={"password": "secret"}
        )


def test_invalid_k_value():
    with pytest.raises(ValueError):
        retrieve_documents(FakeVectorStore(), "test query", k=0)
def test_hybrid_search():
    class FakeCollection:
        def query(self, **kwargs):
            return {
                "ids": [["doc-1", "doc-2"]],
                "documents": [[
                    "Cloud computing provides online services.",
                    "Databases store information."
                ]],
                "metadatas": [
                    [{"source": "cloud.txt"}, {"source": "db.txt"}]
                ]
            }

        def get(self, **kwargs):
            return {
                "ids": ["doc-1", "doc-2", "doc-3"],
                "documents": [
                    "Cloud computing provides online services.",
                    "Databases store information.",
                    "Cloud computing offers scalable resources."
                ],
                "metadatas": [
                    {"source": "cloud.txt"},
                    {"source": "db.txt"},
                    {"source": "cloud.txt"}
                ]
            }

    class HybridFakeStore:
        def __init__(self):
            self._collection = FakeCollection()

    results = retrieve_documents(
        HybridFakeStore(),
        "cloud computing",
        strategy="hybrid",
        k=3
    )

    assert len(results) == 3

    assert all(
        doc.metadata["retrieval_strategy"] == "hybrid"
        for doc in results
    )

    assert any(
        doc.page_content.startswith("Cloud computing offers")
        for doc in results
    )
def test_invalid_lambda_mult():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            lambda_mult=1.5
        )


def test_boolean_lambda_mult():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            lambda_mult=True
        )


def test_invalid_score_threshold():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            score_threshold=1.5
        )


def test_boolean_score_threshold():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            score_threshold=True
        )
def test_invalid_metadata_page():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            strategy="metadata",
            metadata_filter={"page": -1}
        )


def test_boolean_metadata_page():
    with pytest.raises(ValueError):
        retrieve_documents(
            FakeVectorStore(),
            "test query",
            strategy="metadata",
            metadata_filter={"page": True}
        )
def test_hybrid_search_empty_corpus():
    class EmptyCollection:
        def query(self, **kwargs):
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]]
            }

        def get(self, **kwargs):
            return {
                "ids": [],
                "documents": [],
                "metadatas": []
            }

    class EmptyFakeStore:
        def __init__(self):
            self._collection = EmptyCollection()

    results = retrieve_documents(
        EmptyFakeStore(),
        "cloud computing",
        strategy="hybrid"
    )

    assert results == []