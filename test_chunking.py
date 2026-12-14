
from ingestion import load_document
from chunking import (
    fixed_size_chunking,
    recursive_chunking,
    sentence_chunking,
    semantic_chunking
)

documents = load_document("sample_documents/sample.pdf")

strategies = {
    "Fixed Size": fixed_size_chunking,
    "Recursive": recursive_chunking,
    "Sentence Based": sentence_chunking,
    "Semantic": semantic_chunking
}

for name, function in strategies.items():
    print("\n==========", name, "==========")

    chunks = function(documents)

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(chunk.page_content)
