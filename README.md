# 📚 RAG Data Ingestion Pipeline

A document-based Retrieval-Augmented Generation (RAG) application built using Python, Streamlit, LangChain, HuggingFace, ChromaDB and Google Gemini.

The application allows users to upload PDF, TXT and DOCX documents, extract their content, apply different chunking strategies, generate embeddings, store them in a vector database, and ask questions based on the uploaded document.

---

## 🚀 Features

- **Multiple Document Formats:** Supports PDF, TXT and DOCX files.
- **Document Ingestion:** Extracts text and metadata from uploaded documents.
- **Multiple Chunking Strategies:** Implements four different chunking techniques.
- **Embedding Generation:** Converts text chunks into vector embeddings using HuggingFace.
- **Vector Storage:** Stores embeddings and document chunks in ChromaDB.
- **Semantic Retrieval:** Retrieves relevant chunks based on user questions.
- **AI-Powered Answers:** Uses Google Gemini to generate answers from retrieved document content.
- **Source Display:** Allows users to view the retrieved chunks used to generate answers.
- **Hallucination Control:** Instructs the AI to respond when the document does not contain sufficient information.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| LangChain | Document processing and RAG workflow |
| PyPDF | PDF text extraction |
| Docx2txt | DOCX text extraction |
| HuggingFace | Text embedding generation |
| Sentence Transformers | Embedding model |
| ChromaDB | Vector database |
| Google Gemini | AI answer generation |
| python-dotenv | Environment variable management |

### Embedding Model

`sentence-transformers/all-MiniLM-L6-v2`

### Generative AI Model

`gemini-3.5-flash-lite`

---

## 📂 Project Structure

```text
rag-ingestion-pipeline/
│
├── sample_documents/
│   ├── sample.txt
│   ├── sample.pdf
│   ├── sample.docx
│   ├── sample_artificial_intelligence.pdf
│   ├── sample_machine_learning.docx
│   └── sample_cloud_computing.txt
│
├── chroma_db/
│
├── ingestion.py
├── chunking.py
├── vector_store.py
│
├── test_ingestion.py
├── test_chunking.py
├── test_vector_store.py
├── test_retrieval.py
│
├── app.py
├── requirements.txt
├── .env
└── .gitignore
```

**File descriptions:**

| File | Description |
|---|---|
| `ingestion.py` | Loads PDF, TXT and DOCX documents and extracts text. |
| `chunking.py` | Implements four different chunking strategies. |
| `vector_store.py` | Generates embeddings and stores chunks in ChromaDB. |
| `app.py` | Main Streamlit application. |
| `test_ingestion.py` | Tests document loading and text extraction. |
| `test_chunking.py` | Tests the different chunking strategies. |
| `test_vector_store.py` | Tests embedding storage in ChromaDB. |
| `test_retrieval.py` | Tests similarity-based retrieval. |
| `requirements.txt` | Lists the Python dependencies. |
| `.env` | Stores the Google Gemini API key. |
| `.gitignore` | Excludes sensitive and generated files from Git. |

---

## ⚙️ Installation and Setup

Follow these steps to run the project on your local machine.

### Prerequisites

- Python installed on your system.
- Git installed on your system.
- Internet connection for installing dependencies and accessing the Gemini API.
- Google Gemini API key.

### Step 1: Clone the Repository

Open your terminal and run:

```bash
git clone https://github.com/prasannamaradana05-a11y/rag-ingestion-pipeline.git
```

Navigate into the project directory:

```bash
cd rag-ingestion-pipeline
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual GitHub repository URL.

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

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install all required packages:

```bash
pip install -r requirements.txt
```

The embedding model will be downloaded automatically when it is first used. An internet connection is required for the initial download.

### Step 5: Configure the Gemini API Key

Create a file named `.env` in the root project directory.

Add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Get an API key from:

https://aistudio.google.com/

**Important:** Never upload your `.env` file or expose your API key publicly.

---

## ▶️ Running the Application

After completing the installation and configuration, run:

```bash
streamlit run app.py
```

The application will open in your default web browser.

If it does not open automatically, use the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

---

## 📄 How to Use the Application

### 1. Upload Document

- Select a PDF, TXT or DOCX document.
- Choose one of the available chunking strategies.
- Click **Process Document**.

### 2. Processed Chunks

- The application extracts the document content.
- The selected chunking strategy divides the extracted text into smaller chunks.
- The application displays the total number of chunks.
- Expand individual chunks to view their contents and metadata.

### 3. Store Chunks in ChromaDB

- Click **Store Chunks in ChromaDB**.
- The application generates embeddings for the processed chunks.
- The embeddings and corresponding document content are stored in ChromaDB.

### 4. Ask Questions

- Enter a question related to the uploaded document.
- Click **Search**.
- The application retrieves the three most relevant chunks using similarity search.
- Retrieved content is passed to Google Gemini.
- Gemini generates an answer using the provided context.
- Expand **View Retrieved Sources** to inspect the retrieved chunks.

---

## 🧩 Chunking Strategies

The application implements four different chunking techniques.

### 1. Fixed Size Chunking

Divides text into fixed-length chunks.

- Chunk size: 200 characters.
- Overlap: 30 characters.
- Uses a sliding-window approach.

### 2. Recursive Chunking

Uses a hierarchical set of separators to split text into smaller chunks while attempting to preserve meaningful text boundaries.

- Chunk size: 200 characters.
- Chunk overlap: 30 characters.

### 3. Sentence-Based Chunking

Splits text into sentences and groups complete sentences into chunks.

- Target chunk size: approximately 200 characters.
- Attempts to avoid breaking sentences unnecessarily.

### 4. Semantic Chunking

Groups sentences based on their semantic similarity using embeddings.

- Uses the HuggingFace embedding model.
- Creates chunks based on changes in semantic meaning.
- Chunk sizes can vary depending on the content.

---

## 🔄 RAG Pipeline Workflow

The application follows these steps:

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
       Similarity Search
               |
               v
       Retrieve Relevant
             Chunks
               |
               v
       Gemini AI Model
               |
               v
        Generated Answer
```

### Workflow Explanation

1. **Document Ingestion:** Loads the uploaded document using the appropriate document loader.
2. **Text Extraction:** Extracts the document text and associated metadata.
3. **Chunking:** Divides the extracted text using the selected chunking strategy.
4. **Embedding Generation:** Converts the chunks into numerical vector representations.
5. **Vector Storage:** Stores the vectors and their associated text in ChromaDB.
6. **Similarity Search:** Finds relevant document chunks based on the user's question.
7. **Answer Generation:** Sends the retrieved context and question to Gemini.
8. **Final Output:** Displays the generated answer and retrieved source content.

---

## 🧪 Testing

The project includes separate testing scripts for the main components.

Run the following commands from the project root directory:

### Test Document Ingestion

```bash
python test_ingestion.py
```

### Test Chunking Strategies

```bash
python test_chunking.py
```

### Test Vector Storage

```bash
python test_vector_store.py
```

### Test Retrieval

```bash
python test_retrieval.py
```

The test scripts use sample document paths defined inside the respective Python files. Ensure those sample files exist in the expected locations before running the tests.

---

## 🔐 Security and Configuration

- Store API keys in the `.env` file.
- Use `.gitignore` to exclude sensitive files.
- Do not commit virtual environments.
- Do not upload generated ChromaDB data unnecessarily.

Example `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
chroma_db/  # Automatically generated when documents are processed
```

---

## 📌 Notes and Limitations

- The application processes one uploaded document at a time through its interface.
- Semantic chunking may take longer because it uses an embedding model.
- The first embedding model download requires an internet connection.
- Gemini API access requires a valid API key and available API quota.
- The quality of generated answers depends on the retrieved document content and relevance of the chunks.
- If the document does not contain sufficient information, the application instructs Gemini to indicate that limitation.

---

## 🎯 Project Objective

The main objective of this project is to understand and implement a complete RAG-based document ingestion and question-answering workflow.

It demonstrates document loading, text extraction, chunking techniques, embedding generation, vector database storage, similarity-based retrieval and AI-powered answer generation.

---

## 👩‍💻 Author

Developed as an internship project.

**Project:** RAG Data Ingestion Pipeline

**Technologies:** Python, Streamlit, LangChain, HuggingFace, ChromaDB and Google Gemini AI.