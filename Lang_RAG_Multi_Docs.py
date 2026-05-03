import streamlit as st
import tempfile
import os

# Fix warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# LangChain
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader
)
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="AI Document Assistant", layout="wide")

# ---------------- LIGHT UI ---------------- #
st.markdown("""
<style>

/* 🌤️ Background */
.stApp {
    background: linear-gradient(135deg, #f8fafc, #eef2ff);
    color: #1e293b;
}

/* 🧠 Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    color: #1e293b;
}

/* ✨ Subtitle */
.subtitle {
    text-align: center;
    color: #64748b;
    margin-bottom: 20px;
}

/* 💬 Chat container */
.chat-container {
    max-width: 900px;
    margin: auto;
}

/* 🤖 AI bubble */
.ai-msg {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 10px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}

/* 👤 User bubble */
.user-msg {
    background: linear-gradient(90deg, #6366f1, #3b82f6);
    color: white;
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 10px;
    text-align: right;
}

/* 📦 Sidebar */
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}

/* 🔘 Buttons */
.stButton>button {
    border-radius: 8px;
    background: linear-gradient(90deg, #6366f1, #3b82f6);
    color: white;
    border: none;
}

/* ✏️ Inputs */
textarea, input {
    border-radius: 10px !important;
    border: 1px solid #e2e8f0 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown('<div class="title">🔍 KnowledgeLens </div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Intelligent Document Analysis & Retrieval System ⚡</div>', unsafe_allow_html=True)

# ---------------- SESSION ---------------- #
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- SIDEBAR ---------------- #
with st.sidebar:
    st.header("⚙️ Settings")

    groq_api_key = st.text_input("🔑 Groq API Key", type="password")

    uploaded_files = st.file_uploader(
        "📄 Upload Documents",
        type=["pdf", "txt", "csv", "docx"],
        accept_multiple_files=True
    )

    if st.button("🚀 Process Documents"):
        if not groq_api_key:
            st.error("Enter API Key")

        elif not uploaded_files:
            st.error("Upload at least one file")

        else:
            with st.spinner("📚 Processing documents..."):

                all_docs = []

                for file in uploaded_files:
                    suffix = os.path.splitext(file.name)[1]

                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(file.read())
                        path = tmp.name

                    if suffix == ".pdf":
                        loader = PyPDFLoader(path)

                    elif suffix == ".txt":
                        loader = TextLoader(path)

                    elif suffix == ".csv":
                        loader = CSVLoader(path)

                    elif suffix == ".docx":
                        loader = Docx2txtLoader(path)

                    else:
                        continue

                    docs = loader.load()
                    all_docs.extend(docs)

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                docs = splitter.split_documents(all_docs)

                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                vectorstore = Chroma.from_documents(docs, embeddings)

                llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name="llama-3.1-8b-instant",
                    temperature=0.3
                )

                st.session_state.qa_chain = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=vectorstore.as_retriever()
                )

                st.success(f"✅ {len(uploaded_files)} documents processed!")

# ---------------- CHAT ---------------- #
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ai-msg">{msg["content"]}</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

prompt = st.chat_input("💬 Ask something about your documents...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    if st.session_state.qa_chain is None:
        response = "⚠️ Please upload and process documents first."
    else:
        try:
            result = st.session_state.qa_chain.invoke({
                "question": prompt,
                "chat_history": []
            })
            response = result["answer"]
        except Exception as e:
            response = str(e)

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()