
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

query = "What is the main topic of this document?"

results = vector_store.similarity_search(query, k=3)

print("Retrieved Chunks:")

for i, doc in enumerate(results):
    print(f"\nChunk {i+1}:")
    print(doc.page_content)
