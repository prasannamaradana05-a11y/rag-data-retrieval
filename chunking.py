
import re
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker


# 1. Fixed-size chunking
def fixed_size_chunking(documents):
    chunks = []
    for doc in documents:
        text = doc.page_content
        for i in range(0, len(text), 170):
            chunks.append(Document(
                page_content=text[i:i + 200],
                metadata=doc.metadata
            ))
    return chunks


# 2. Recursive chunking
def recursive_chunking(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30
    )
    return splitter.split_documents(documents)


# 3. Sentence-based chunking
def sentence_chunking(documents):
    chunks = []

    for doc in documents:
        sentences = re.split(r'(?<=[.!?])\s+', doc.page_content)
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) > 200 and current:
                chunks.append(Document(
                    page_content=current.strip(),
                    metadata=doc.metadata
                ))
                current = ""

            current += sentence + " "

        if current.strip():
            chunks.append(Document(
                page_content=current.strip(),
                metadata=doc.metadata
            ))

    return chunks


# 4. Semantic chunking
def semantic_chunking(documents):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    splitter = SemanticChunker(embeddings)
    return splitter.split_documents(documents)
