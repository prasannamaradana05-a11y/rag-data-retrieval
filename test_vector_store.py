
from ingestion import load_document
from chunking import recursive_chunking
from vector_store import create_vector_store

documents = load_document("sample_documents/sample.txt")

chunks = recursive_chunking(documents)

vector_store = create_vector_store(chunks)

print("Chunks stored successfully!")
print("Total chunks:", len(chunks))
