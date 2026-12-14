
import streamlit as st
import tempfile
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from ingestion import load_document
from chunking import (
    fixed_size_chunking,
    recursive_chunking,
    sentence_chunking,
    semantic_chunking
)
from vector_store import create_vector_store

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Load environment variables
load_dotenv()


# Page configuration
st.set_page_config(
    page_title="RAG Data Ingestion Pipeline",
    page_icon="📚",
    layout="wide"
)


# Application heading
st.title("📚 RAG Data Ingestion Pipeline")

st.markdown(
    "Upload documents, apply different chunking strategies, "
    "generate embeddings, and ask questions using AI."
)

st.divider()


# Initialize session state
if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "stored" not in st.session_state:
    st.session_state.stored = False


# Chunking strategies
strategies = {
    "Fixed Size": fixed_size_chunking,
    "Recursive": recursive_chunking,
    "Sentence Based": sentence_chunking,
    "Semantic": semantic_chunking
}


# 1. Upload document
st.header("1. Upload Document")

col1, col2 = st.columns([2, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Choose a PDF, TXT or DOCX file",
        type=["pdf", "txt", "docx"]
    )

with col2:
    strategy = st.selectbox(
        "Choose Chunking Strategy",
        list(strategies.keys())
    )

if uploaded_file:
    st.success(f"Selected file: {uploaded_file.name}")


# Process document
if st.button(
    "⚙️ Process Document",
    disabled=uploaded_file is None,
    use_container_width=True
):

    temp_path = None

    st.session_state.chunks = None
    st.session_state.stored = False

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(uploaded_file.name)[1]
        ) as temp:

            temp.write(uploaded_file.getvalue())
            temp_path = temp.name

        with st.spinner("Extracting text and creating chunks..."):

            documents = load_document(temp_path)

            for doc in documents:
                doc.metadata["source"] = uploaded_file.name

            chunks = strategies[strategy](documents)

            st.session_state.chunks = chunks

        st.success("Document processed successfully!")

    except Exception as e:
        st.error(f"Processing error: {e}")

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# 2. Display processed chunks
if st.session_state.chunks is not None:

    st.divider()
    st.header("2. Processed Chunks")

    chunks = st.session_state.chunks

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Chunks", len(chunks))

    with col2:
        st.metric("Chunking Strategy", strategy)

    with col3:
        st.metric(
            "Document",
            uploaded_file.name if uploaded_file else "Uploaded"
        )

    st.subheader("Explore Your Chunks")

    for i, chunk in enumerate(chunks):

        with st.expander(f"📄 Chunk {i + 1}"):

            st.markdown(chunk.page_content)

            st.caption(
                f"Source: {chunk.metadata.get('source', 'Unknown')}"
            )

            st.caption(
                f"Page: {chunk.metadata.get('page', 'N/A')}"
            )

    st.divider()

    # Store chunks in ChromaDB
    if st.button(
        "💾 Store Chunks in ChromaDB",
        use_container_width=True
    ):

        try:
            with st.spinner(
                "Generating embeddings and storing in ChromaDB..."
            ):

                create_vector_store(chunks)

            st.session_state.stored = True

            st.success("Chunks stored successfully in ChromaDB!")

        except Exception as e:
            st.error(f"Storage error: {e}")


# 3. Ask questions
st.divider()

st.header("3. Ask Questions")

st.markdown(
    "Ask questions about your uploaded document. "
    "The system retrieves relevant chunks and generates an answer using Gemini."
)

query = st.text_input(
    "Enter your question",
    placeholder="Example: What is Artificial Intelligence?"
)


# Search and generate answer
if st.button("🔍 Search", use_container_width=True):

    if not query.strip():

        st.warning("Please enter a question.")

    elif not st.session_state.stored:

        st.warning("Please process and store a document first.")

    elif not os.getenv("GOOGLE_API_KEY"):

        st.error("Gemini API key not found. Check your .env file.")

    else:

        try:
            # Retrieve relevant chunks
            with st.spinner("Searching for relevant information..."):

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                vector_store = Chroma(
                    collection_name="rag_documents",
                    persist_directory="./chroma_db",
                    embedding_function=embeddings
                )

                results = vector_store.similarity_search(
                    query,
                    k=3
                )

            if results:

                # Prepare context
                context = "\n\n".join(
                    [
                        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
                        f"Page: {doc.metadata.get('page', 'N/A')}\n"
                        f"Content: {doc.page_content}"
                        for doc in results
                    ]
                )

                # Generate answer using Gemini
                with st.spinner("Generating answer using Gemini AI..."):

                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.5-flash-lite",
                        temperature=0.2
                    )

                    prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the information
available in the provided context.

Instructions:
1. Give a clear and understandable answer.
2. Do not invent or assume information.
3. If the context does not contain the answer,
   clearly say that the document does not contain
   sufficient information.
4. Keep the answer relevant to the question.

Context:
{context}

User Question:
{query}

Answer:
"""

                    response = llm.invoke(prompt)

                # Display generated answer
                st.subheader("💡 Generated Answer")

                answer = response.content

                if isinstance(answer, list):
                    answer = "".join(
                        item.get("text", "") if isinstance(item, dict)
                        else getattr(item, "text", "")
                        for item in answer
                    )

                st.markdown(answer)

                # Display retrieved sources
                with st.expander("📚 View Retrieved Sources"):

                    for i, doc in enumerate(results):

                        st.markdown(f"**Source {i + 1}**")

                        st.write(doc.page_content)

                        st.caption(
                            f"Document: {doc.metadata.get('source', 'Unknown')}"
                        )

                        st.caption(
                            f"Page: {doc.metadata.get('page', 'N/A')}"
                        )

            else:
                st.info("No relevant chunks found.")

        except Exception as e:
            st.error(f"Search error: {e}")


# Footer
st.divider()

st.markdown(
    "RAG Data Ingestion Pipeline | Built using "
    "Python, Streamlit, LangChain, ChromaDB and Gemini AI"
)
