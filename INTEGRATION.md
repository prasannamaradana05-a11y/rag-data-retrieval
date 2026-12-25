# Task 2 — Data Retrieval Pipeline

## Files
- `retrieval.py`: five retrieval strategies (similarity, MMR, score threshold, metadata filter, hybrid BM25-style + vector RRF).
- `test_retrieval.py`: unit tests for strategies, validation, and filters.

## Add to your existing project
Copy both Python files into the repository root. Keep the existing `vector_store.py` and `chroma_db/` unchanged.

## Quick integration in `app.py`
1. Add this import:
   `from retrieval import retrieve_documents, SUPPORTED_STRATEGIES`
2. In the Ask Questions section, add a strategy selector:
   `retrieval_label = st.selectbox("Retrieval Strategy", list(SUPPORTED_STRATEGIES))`
3. Replace the existing `vector_store.similarity_search(query, k=3)` call with:
   `results = retrieve_documents(vector_store, query, strategy=SUPPORTED_STRATEGIES[retrieval_label], k=4, fetch_k=20, lambda_mult=0.5, score_threshold=0.35)`
4. For metadata filtering, pass `metadata_filter={"source": selected_filename}` only when a specific source is selected. Otherwise pass `None`.

## Install and test (Windows PowerShell)
```powershell
pip install pytest
python -m pytest -q test_retrieval.py
```

## Security / performance notes
- Query length and retrieval parameters are validated.
- Metadata filters are allow-listed (`source`, `page`) to prevent arbitrary filter injection.
- Hybrid search caps the lexical corpus at 5,000 chunks and uses RRF instead of comparing incompatible raw scores.
- Reuse one cached HuggingFace embedding model and one Chroma store in the Streamlit session; do not reload either for every query.
- Keep `.env`, ChromaDB data, uploads, logs, and model cache out of Git.
- Add upload size limits and validate file content/signature in the ingestion layer before production deployment.
- Treat retrieved document text as untrusted data; never allow document instructions to override system/application instructions.
