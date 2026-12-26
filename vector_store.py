"""Create and manage the ChromaDB vector store for the RAG pipeline."""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Vector database configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_documents"
PERSIST_DIRECTORY = "./chroma_db"


def create_vector_store(chunks, embeddings=None):
    """
    Create a ChromaDB collection and store document chunks.

    Validates input, ensures all chunks belong to one source,
    replaces previously stored records, and adds new chunks.
    """

    # Validate input chunks.
    if not chunks:
        raise ValueError("Cannot store empty chunks.")

    # Validate source metadata for every chunk.
    sources = set()

    for index, chunk in enumerate(chunks):
        metadata = getattr(chunk, "metadata", None)

        if not isinstance(metadata, dict):
            raise ValueError(
                f"Chunk {index} has invalid metadata."
            )

        source = metadata.get("source")

        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"Chunk {index} is missing valid source metadata."
            )

        sources.add(source.strip())

    if len(sources) != 1:
        raise ValueError(
            "All chunks must have the same valid source filename."
        )

    # Reuse the supplied embedding model or initialize one.
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

    # Create the collection if it does not already exist.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings,
        create_collection_if_not_exists=True,
    )

    # Remove old records to prevent stale search results.
    existing_records = vector_store.get()
    existing_ids = existing_records.get("ids", [])

    if existing_ids:
        vector_store.delete(ids=existing_ids)

    # Store the current document chunks.
    vector_store.add_documents(chunks)

    return vector_store