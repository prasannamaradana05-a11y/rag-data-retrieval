
from ingestion import load_document

file_path = "sample_documents/sample.docx"

documents = load_document(file_path)

print("Total documents:", len(documents))

for doc in documents:
    print("\nExtracted Text:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)
