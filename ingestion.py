
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader
)


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def load_document(file_path):

    # Validate file path
    if not file_path:
        raise ValueError("File path cannot be empty.")

    path = Path(file_path)

    # Validate file existence
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError("Provided path must point to a file.")

    # Validate file extension
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Supported formats are PDF, TXT and DOCX."
        )

    # Select appropriate loader
    if extension == ".pdf":
        loader = PyPDFLoader(str(path))

    elif extension == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")

    else:
        loader = Docx2txtLoader(str(path))

    # Load document
    documents = loader.load()

    # Validate extracted content
    if not documents:
        raise ValueError("No content could be extracted from the file.")

    if not any(doc.page_content.strip() for doc in documents):
        raise ValueError("The uploaded document contains no readable text.")

    return documents
