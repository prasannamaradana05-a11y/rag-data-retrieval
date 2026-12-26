# RAG Data Retrieval Pipeline

A document-based **Retrieval-Augmented Generation (RAG)** application built using Python, Streamlit, LangChain, HuggingFace, ChromaDB, and Google Gemini AI.

This application allows users to upload PDF, TXT, and DOCX documents, extract their content, experiment with different chunking and retrieval strategies, generate embeddings, store document chunks in a vector database, and ask questions using AI-generated answers grounded in the uploaded documents.

## Features

- **Multiple Document Formats:** Supports PDF, TXT, and DOCX files.
- **Document Ingestion:** Extracts text and metadata from uploaded documents.
- **Multiple Chunking Strategies:** Implements Fixed Size, Recursive, Sentence-Based, and Semantic Chunking.
- **Embedding Generation:** Generates vector embeddings using HuggingFace.
- **Vector Database:** Stores document chunks and embeddings using ChromaDB.
- **Multiple Retrieval Strategies:** Supports Similarity Search, MMR, Score Threshold, Metadata Filter, and Hybrid Search.
- **AI-Powered Question Answering:** Uses Google Gemini to generate answers from retrieved document context.
- **Source Display:** Displays retrieved document chunks for transparency.
- **Context-Based Answers:** Instructs the AI to answer using retrieved context and indicate when sufficient information is unavailable.
- **Automated Testing:** Includes tests for ingestion, chunking, retrieval, and vector storage.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | Document processing and RAG workflow |
| PyPDF | PDF text extraction |
| Docx2txt | DOCX text extraction |
| HuggingFace | Embedding generation |
| Sentence Transformers | Embedding model |
| ChromaDB | Vector database |
| Google Gemini AI | Answer generation |
| python-dotenv | Environment variable management |
| Pytest | Automated testing |

### Models

**Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`

**Generative AI Model:** `gemini-3.5-flash-lite`

## Project Structure

```text
rag-data-retrieval/
│
├── sample_documents/
│   └── sample.txt
│
├── ingestion.py
├── chunking.py
├── vector_store.py
├── retrieval.py
├── app.py
│
├── test_ingestion.py
├── test_chunking.py
├── test_vector_store.py
├── test_retrieval.py
│
├── INTEGRATION.md
├── requirements.txt
├── .gitignore
└── README.md
```

### Main File Descriptions

| File | Description |
|---|---|
| `ingestion.py` | Loads PDF, TXT, and DOCX documents and extracts their content. |
| `chunking.py` | Implements four document chunking strategies. |
| `vector_store.py` | Generates embeddings and stores document chunks in ChromaDB. |
| `retrieval.py` | Implements five retrieval strategies. |
| `app.py` | Main Streamlit application. |
| `test_ingestion.py` | Tests document ingestion. |
| `test_chunking.py` | Tests chunking strategies. |
| `test_vector_store.py` | Tests vector storage. |
| `test_retrieval.py` | Tests retrieval strategies. |
| `INTEGRATION.md` | Contains integration-related documentation. |
| `requirements.txt` | Lists project dependencies. |
| `.gitignore` | Excludes sensitive and generated files from Git. |

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Internet connection
- Google Gemini API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/prasannamaradana05-a11y/rag-data-retrieval.git
```

Navigate to the project directory:

```bash
cd rag-data-retrieval
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

The embedding model is downloaded automatically when first used. An internet connection is required.

### Step 5: Configure the Gemini API Key

Create a `.env` file in the root project directory.

Add your API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your `.env` file or expose your API key publicly.

## Running the Application

Run the following command from the project directory:

```bash
streamlit run app.py
```

The application will open in your browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

## How to Use the Application

### 1. Upload a Document

- Upload a PDF, TXT, or DOCX file.
- Select the required chunking strategy.
- Process the uploaded document.

### 2. Explore Processed Chunks

- View the total number of generated chunks.
- Explore individual chunks and their content.
- Inspect the selected chunking strategy.

### 3. Store the Document

- Store the processed chunks in ChromaDB.
- Generate embeddings using the HuggingFace embedding model.
- Save the document content and corresponding vectors in the vector database.

### 4. Ask Questions

- Enter a question related to the uploaded document.
- Select a retrieval strategy.
- Retrieve relevant document chunks.
- Pass the retrieved context to Google Gemini.
- View the generated answer and retrieved sources.

## Chunking Strategies

The application supports four chunking techniques.

### 1. Fixed Size Chunking

Divides text into chunks of a predefined size.

- Chunk size: 200 characters.
- Overlap: 30 characters.
- Uses a sliding-window approach.

### 2. Recursive Chunking

Splits text using a hierarchy of separators while attempting to preserve meaningful text boundaries.

- Chunk size: 200 characters.
- Overlap: 30 characters.

### 3. Sentence-Based Chunking

Splits text into sentences and groups sentences into chunks.

- Target chunk size: approximately 200 characters.
- Attempts to preserve complete sentences.

### 4. Semantic Chunking

Groups sentences based on semantic similarity.

- Uses HuggingFace embeddings.
- Identifies changes in semantic meaning.
- Generates variable-sized chunks.

## Retrieval Strategies

The application implements five retrieval strategies.

### 1. Similarity Search

Retrieves document chunks based on their semantic similarity to the user's question.

### 2. Maximum Marginal Relevance (MMR)

Balances relevance and diversity to reduce redundant retrieved chunks.

### 3. Score Threshold

Retrieves chunks that satisfy a configured relevance score threshold.

### 4. Metadata Filter

Filters retrieved documents using metadata such as source filename and page information.

### 5. Hybrid Search

Combines semantic similarity with keyword-based retrieval to improve relevant document retrieval.

## RAG Pipeline Workflow

```text
          Document Upload
                 |
                 v
          Document Ingestion
                 |
                 v
           Text Extraction
                 |
                 v
           Chunking Strategy
                 |
                 v
         Embedding Generation
                 |
                 v
              ChromaDB
                 |
                 v
           User Question
                 |
                 v
         Retrieval Strategy
                 |
                 v
        Relevant Document Chunks
                 |
                 v
           Gemini AI Model
                 |
                 v
           Generated Answer
                 |
                 v
        Display Answer and Sources
```

### Workflow Explanation

1. **Document Ingestion:** Loads the uploaded document using the appropriate loader.
2. **Text Extraction:** Extracts text and associated metadata.
3. **Chunking:** Divides the extracted content using the selected chunking strategy.
4. **Embedding Generation:** Converts document chunks into numerical vector representations.
5. **Vector Storage:** Stores embeddings and document chunks in ChromaDB.
6. **Retrieval:** Finds relevant chunks based on the user's question and selected retrieval strategy.
7. **Answer Generation:** Sends the retrieved context and question to Google Gemini.
8. **Final Output:** Displays the generated answer and retrieved source chunks.

## Testing

The project includes automated tests for its main components.

Run all tests from the project root directory:

```bash
python -m pytest -v
```

### Test Individual Components

**Document Ingestion:**

```bash
python -m pytest test_ingestion.py -v
```

**Chunking Strategies:**

```bash
python -m pytest test_chunking.py -v
```

**Retrieval Strategies:**

```bash
python -m pytest test_retrieval.py -v
```

**Vector Storage:**

```bash
python -m pytest test_vector_store.py -v
```

### Test Results

The complete automated test suite has been executed successfully.

**34 tests passed.**

The tests cover document loading, chunking strategies, retrieval methods, input validation, and vector storage.

## Security and Configuration

- Store API keys in the `.env` file.
- Keep `.env` excluded from version control.
- Do not commit virtual environments or generated database files.
- Use `.gitignore` to prevent sensitive files from being uploaded.

## Author

**Developed as an internship project.**

**Project:** RAG Data Retrieval Pipeline

**Technologies:** Python, Streamlit, LangChain, HuggingFace, ChromaDB, and Google Gemini AI.

**GitHub Repository:** https://github.com/prasannamaradana05-a11y/rag-data-retrieval
