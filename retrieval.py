
"""Secure, configurable retrieval strategies for the RAG pipeline."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.documents import Document


SUPPORTED_STRATEGIES = {
    "Similarity Search": "similarity",
    "MMR": "mmr",
    "Score Threshold": "threshold",
    "Metadata Filter": "metadata",
    "Hybrid Search": "hybrid",
}

MAX_QUERY_LENGTH = 2_000
MAX_K = 20
MAX_FETCH_K = 100
MAX_HYBRID_CORPUS = 5_000

_ALLOWED_FILTERS = {"source", "page"}
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise TypeError("Query must be text.")

    query = query.strip()

    if not query:
        raise ValueError("Please enter a question.")

    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Question is too long (maximum {MAX_QUERY_LENGTH} characters)."
        )

    return query


def _validate_options(
    k: int,
    fetch_k: int,
    lambda_mult: float,
    score_threshold: float,
    metadata_filter: dict | None,
) -> dict | None:

    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_K}.")

    if (
        isinstance(fetch_k, bool)
        or not isinstance(fetch_k, int)
        or not 1 <= fetch_k <= MAX_FETCH_K
    ):
        raise ValueError(
            f"fetch_k must be an integer between 1 and {MAX_FETCH_K}."
        )

    if (
        isinstance(lambda_mult, bool)
        or not isinstance(lambda_mult, (int, float))
        or not math.isfinite(lambda_mult)
        or not 0 <= lambda_mult <= 1
    ):
        raise ValueError("lambda_mult must be between 0 and 1.")

    if (
        isinstance(score_threshold, bool)
        or not isinstance(score_threshold, (int, float))
        or not math.isfinite(score_threshold)
        or not 0 <= score_threshold <= 1
    ):
        raise ValueError("score_threshold must be between 0 and 1.")

    if metadata_filter is None:
        return None

    if not isinstance(metadata_filter, dict):
        raise TypeError("Metadata filter must be a dictionary.")

    if not metadata_filter:
        return None

    clean: dict[str, Any] = {}

    for key, value in metadata_filter.items():

        if key not in _ALLOWED_FILTERS:
            raise ValueError(f"Unsupported metadata filter: {key}")

        if key == "source":
            if (
                not isinstance(value, str)
                or not value.strip()
                or len(value) > 255
            ):
                raise ValueError(
                    "source filter must be a non-empty string of at most 255 characters."
                )

            clean[key] = value.strip()

        elif key == "page":
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    "page filter must be a non-negative integer."
                )

            clean[key] = value

    return clean or None


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _document_from_chroma(
    doc_id: str,
    content: str,
    metadata: dict | None,
) -> Document:

    safe_metadata = dict(metadata or {})

    safe_metadata.setdefault("chunk_id", doc_id)

    return Document(
        page_content=content or "",
        metadata=safe_metadata,
    )


def _hybrid_search(
    vector_store,
    query: str,
    k: int,
    where: dict | None,
) -> list[Document]:

    """Combine dense vector and lexical rankings using Reciprocal Rank Fusion."""

    collection = getattr(vector_store, "_collection", None)

    if collection is None:
        raise RuntimeError(
            "Hybrid retrieval requires a Chroma vector store."
        )

    where_args = {"where": where} if where else {}

    vector_result = collection.query(
        query_texts=[query],
        n_results=min(max(k * 5, 20), MAX_FETCH_K),
        include=["documents", "metadatas", "distances"],
        **where_args,
    )

    corpus = collection.get(
        limit=MAX_HYBRID_CORPUS,
        include=["documents", "metadatas"],
        **where_args,
    )

    vector_ids = (vector_result.get("ids") or [[]])[0]

    corpus_ids = corpus.get("ids") or []
    corpus_docs = corpus.get("documents") or []
    corpus_meta = corpus.get("metadatas") or []

    query_terms = set(_tokens(query))

    if not query_terms:
        return []

    # Lightweight BM25-style lexical ranking.
    tokenized = [_tokens(doc or "") for doc in corpus_docs]

    doc_freq = Counter(
        term for terms in tokenized for term in set(terms)
    )

    total_docs = max(len(tokenized), 1)

    # Calculate average document length only once.
    average_length = (
        sum(len(terms) for terms in tokenized) / total_docs
    )

    lexical_scores = []

    for idx, terms in enumerate(tokenized):

        counts = Counter(terms)

        length_norm = 1.0 + 0.25 * (
            len(terms) / max(average_length, 1)
        )

        score = 0.0

        for term in query_terms:

            if counts[term]:

                idf = math.log(
                    1 + (total_docs - doc_freq[term] + 0.5)
                    / (doc_freq[term] + 0.5)
                )

                tf = counts[term]

                score += idf * (
                    (tf * 2.2) / (tf + 1.2 * length_norm)
                )

        if score > 0:
            lexical_scores.append((score, idx))

    lexical_scores.sort(reverse=True)

    lexical_ids = [
        corpus_ids[idx]
        for _, idx in lexical_scores[:MAX_FETCH_K]
    ]

    vector_rank = {
        doc_id: rank
        for rank, doc_id in enumerate(vector_ids, start=1)
    }

    lexical_rank = {
        doc_id: rank
        for rank, doc_id in enumerate(lexical_ids, start=1)
    }

    # Reciprocal Rank Fusion.
    all_ids = set(vector_rank) | set(lexical_rank)

    fused = sorted(
        all_ids,
        key=lambda doc_id: (
            (
                1 / (60 + vector_rank[doc_id])
                if doc_id in vector_rank else 0
            )
            +
            (
                1 / (60 + lexical_rank[doc_id])
                if doc_id in lexical_rank else 0
            )
        ),
        reverse=True,
    )

    metadata_by_id = {
        doc_id: (
            corpus_meta[idx]
            if idx < len(corpus_meta) else {}
        )
        for idx, doc_id in enumerate(corpus_ids)
    }

    content_by_id = {
        doc_id: (
            corpus_docs[idx]
            if idx < len(corpus_docs) else ""
        )
        for idx, doc_id in enumerate(corpus_ids)
    }

    # Include dense-only results outside the lexical corpus.
    dense_docs = (vector_result.get("documents") or [[]])[0]
    dense_meta = (vector_result.get("metadatas") or [[]])[0]

    for idx, doc_id in enumerate(vector_ids):

        if doc_id not in content_by_id:

            content_by_id[doc_id] = (
                dense_docs[idx]
                if idx < len(dense_docs) else ""
            )

            metadata_by_id[doc_id] = (
                dense_meta[idx]
                if idx < len(dense_meta) else {}
            )

    results = []

    for doc_id in fused[:k]:

        doc = _document_from_chroma(
            doc_id,
            content_by_id.get(doc_id, ""),
            metadata_by_id.get(doc_id),
        )

        doc.metadata["retrieval_strategy"] = "hybrid"

        results.append(doc)

    return results


def retrieve_documents(
    vector_store,
    query: str,
    strategy: str = "similarity",
    k: int = 4,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
    score_threshold: float = 0.35,
    metadata_filter: dict | None = None,
) -> list[Document]:

    """Retrieve documents using one of five supported strategies.

    strategy: similarity | mmr | threshold | metadata | hybrid
    Metadata filters intentionally allow only source and page fields.
    """

    query = _validate_query(query)

    clean_filter = _validate_options(
        k,
        fetch_k,
        lambda_mult,
        score_threshold,
        metadata_filter,
    )

    aliases = {
        "similarity search": "similarity",
        "similarity": "similarity",
        "mmr": "mmr",
        "score threshold": "threshold",
        "threshold": "threshold",
        "metadata filter": "metadata",
        "metadata": "metadata",
        "hybrid search": "hybrid",
        "hybrid": "hybrid",
    }

    normalized = aliases.get(str(strategy).strip().lower())

    if normalized is None:
        raise ValueError(
            f"Unsupported retrieval strategy: {strategy}"
        )

    where = clean_filter

    if normalized == "mmr":

        docs = vector_store.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=max(fetch_k, k),
            lambda_mult=float(lambda_mult),
            filter=where,
        )

    elif normalized == "threshold":

        scored = vector_store.similarity_search_with_relevance_scores(
            query,
            k=max(k * 3, k),
            filter=where,
        )

        docs = [
            doc
            for doc, score in scored
            if score >= score_threshold
        ][:k]

    elif normalized == "hybrid":

        docs = _hybrid_search(
            vector_store,
            query,
            k,
            where,
        )

    else:

        # Metadata strategy is similarity search with a validated filter.
        docs = vector_store.similarity_search(
            query,
            k=k,
            filter=where,
        )

    for doc in docs:

        doc.metadata = dict(doc.metadata or {})

        doc.metadata.setdefault(
            "retrieval_strategy",
            normalized,
        )

    return docs
