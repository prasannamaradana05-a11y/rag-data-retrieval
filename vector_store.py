
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def create_vector_store(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name="rag_documents",
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )

    # Remove previously stored chunks from the same file
    if chunks:
        source = chunks[0].metadata.get("source")

        if source:
            existing = vector_store.get(
                where={"source": source}
            )

            if existing["ids"]:
                vector_store.delete(ids=existing["ids"])

    vector_store.add_documents(chunks)

    return vector_store
