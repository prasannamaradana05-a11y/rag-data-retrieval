
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker


CHUNK_SIZE = 200
CHUNK_OVERLAP = 30
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def validate_documents(documents):
    if documents is None:
        raise ValueError("Documents cannot be None.")

    for index, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise ValueError(
                f"Item {index + 1} must be a Document object."
            )

        if not doc.page_content.strip():
            raise ValueError(
                f"Document {index + 1} contains empty content."
            )


# 1. Fixed-size chunking
def fixed_size_chunking(documents):
    validate_documents(documents)

    chunks = []

    for doc in documents:
        text = doc.page_content

        for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk_text = text[i:i + CHUNK_SIZE]

            if chunk_text.strip():
                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata=doc.metadata.copy()
                    )
                )

    return chunks


# 2. Recursive chunking
def recursive_chunking(documents):
    validate_documents(documents)

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(documents)


# 3. Sentence-based chunking
def sentence_chunking(documents):
    validate_documents(documents)

    chunks = []

    for doc in documents:
        sentences = re.split(
            r'(?<=[.!?])\s+',
            doc.page_content.strip()
        )

        current = ""

        for sentence in sentences:

            # Split unusually long sentences into smaller pieces
            if len(sentence) > CHUNK_SIZE:
                if current.strip():
                    chunks.append(
                        Document(
                            page_content=current.strip(),
                            metadata=doc.metadata.copy()
                        )
                    )
                    current = ""

                for i in range(0, len(sentence), CHUNK_SIZE):
                    piece = sentence[i:i + CHUNK_SIZE]

                    if piece.strip():
                        chunks.append(
                            Document(
                                page_content=piece.strip(),
                                metadata=doc.metadata.copy()
                            )
                        )

                continue

            if len(current) + len(sentence) + 1 > CHUNK_SIZE:
                if current.strip():
                    chunks.append(
                        Document(
                            page_content=current.strip(),
                            metadata=doc.metadata.copy()
                        )
                    )

                current = sentence
            else:
                current += (" " if current else "") + sentence

        if current.strip():
            chunks.append(
                Document(
                    page_content=current.strip(),
                    metadata=doc.metadata.copy()
                )
            )

    return chunks


# 4. Semantic chunking
def semantic_chunking(documents):
    validate_documents(documents)

    if not documents:
        return []

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    splitter = SemanticChunker(embeddings)

    return splitter.split_documents(documents)
