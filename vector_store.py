
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_documents"
PERSIST_DIRECTORY = "./chroma_db"


def create_vector_store(chunks):

    # Validate input
    if not chunks:
        raise ValueError("Cannot store empty chunks.")

    # Validate source metadata
    sources = {
        chunk.metadata.get("source")
        for chunk in chunks
        if chunk.metadata.get("source")
    }

    if len(sources) != 1:
        raise ValueError(
            "All chunks must have the same valid source filename."
        )

    source = sources.pop()

    if not source.strip():
        raise ValueError("Source filename cannot be empty.")

    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Initialize ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )

    # Remove all previously stored documents
    existing = vector_store.get()

    existing_ids = existing.get("ids", [])

    if existing_ids:
        vector_store.delete(ids=existing_ids)

    # Store only the current document
    vector_store.add_documents(chunks)

    return vector_store
