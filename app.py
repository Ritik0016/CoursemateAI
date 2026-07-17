import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import PyPDFLoader
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
# pyrefly: ignore [missing-import]
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
# pyrefly: ignore [missing-import]
from langchain_mistralai import ChatMistralAI

load_dotenv()

# ── Page Config ──
st.set_page_config(page_title="CoursemateAI", page_icon="📚", layout="centered")

# ── Custom CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global Reset ── */
html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
}

/* Lock to viewport – no page scroll */
section.main > div.block-container {
    max-height: 100vh;
    overflow: hidden;
    padding-top: 1.5rem;
    padding-bottom: 0;
}

/* ── Uniform base text size ── */
html, body, p, span, li, label, div {
    font-size: 0.92rem !important;
    line-height: 1.55;
}

/* ── Header ── */
.main-title {
    text-align: center;
    font-size: 1.75rem !important;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.1rem 0;
    letter-spacing: -0.3px;
}

.subtitle {
    text-align: center;
    color: #94a3b8;
    font-size: 0.85rem !important;
    margin: 0 0 1rem 0;
    letter-spacing: 0.2px;
}

/* ── Chat area: fill remaining space and scroll internally ── */
div[data-testid="stChatMessageContainer"] {
    max-height: calc(100vh - 210px);
    overflow-y: auto;
    scrollbar-width: thin;
    scrollbar-color: rgba(99,102,241,0.25) transparent;
    padding-right: 4px;
}
div[data-testid="stChatMessageContainer"]::-webkit-scrollbar {
    width: 5px;
}
div[data-testid="stChatMessageContainer"]::-webkit-scrollbar-thumb {
    background: rgba(99,102,241,0.3);
    border-radius: 10px;
}

/* ── Chat bubbles ── */
.stChatMessage {
    border-radius: 14px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99,102,241,0.08);
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.5rem;
    animation: fadeSlide 0.3s ease-out;
}
.stChatMessage p {
    font-size: 0.9rem !important;
}

@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Chat input ── */
div[data-testid="stChatInput"] {
    border-top: 1px solid rgba(99,102,241,0.12);
    padding-top: 0.4rem;
}
div[data-testid="stChatInput"] textarea {
    font-size: 0.9rem !important;
    border-radius: 10px;
}

/* ── File uploader ── */
div[data-testid="stFileUploader"] {
    border: 2px dashed rgba(99,102,241,0.45);
    border-radius: 12px;
    padding: 0.75rem;
    transition: border-color 0.25s ease;
}
div[data-testid="stFileUploader"]:hover {
    border-color: #8b5cf6;
}

/* ── Sidebar polish ── */
section[data-testid="stSidebar"] {
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
}
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
    font-size: 0.95rem !important;
    font-weight: 600;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {
    font-size: 0.82rem !important;
}
section[data-testid="stSidebar"] .stButton > button {
    font-size: 0.82rem !important;
    border-radius: 8px;
    padding: 0.45rem 0.8rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(99,102,241,0.25);
}

/* ── Status boxes ── */
.success-box {
    background: linear-gradient(135deg, #065f46, #064e3b);
    border: 1px solid #10b981;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    color: #a7f3d0;
    margin: 0.4rem 0;
    font-size: 0.82rem !important;
}

.info-box {
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 1px solid rgba(99,102,241,0.4);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    color: #c7d2fe;
    margin: 0.4rem 0;
    font-size: 0.82rem !important;
}

/* ── Spinner ── */
.stSpinner > div {
    font-size: 0.85rem !important;
}

/* ── Hide Streamlit footer & hamburger ── */
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Shared Resources (cached) ──
@st.cache_resource
def get_embedding_model():
    return HuggingFaceEndpointEmbeddings(repo_id="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource
def get_chat_model():
    return ChatMistralAI(model="mistral-small-latest")


def get_vector_store(embedding_model):
    return Chroma(
        embedding_function=embedding_model,
        collection_name="coursemate",
        persist_directory="./dbChroma",
    )


def load_pdf_into_store(pdf_path, embedding_model):
    """Load a PDF, split it, and add to the vector store."""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    splitted_docs = splitter.split_documents(docs)

    Chroma.from_documents(
        documents=splitted_docs,
        embedding=embedding_model,
        collection_name="coursemate",
        persist_directory="./dbChroma"
    )

    return len(docs), len(splitted_docs)


# ── Initialize models ──
embedding_model = get_embedding_model()
chat_model = get_chat_model()

# ── Prompt Template ──
template = ChatPromptTemplate([
    ("system", """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),
    ("human", """Context:
{context}

Question:
{question}
""")
])


# ── Header ──
st.markdown('<h1 class="main-title">📚 CoursemateAI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload your books and ask questions about them</p>', unsafe_allow_html=True)

# ── Sidebar: Upload Books ──
with st.sidebar:
    st.markdown("### 📖 Load a New Book")
    st.markdown("Upload a PDF to add it to the knowledge base.")

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], label_visibility="collapsed")

    if uploaded_file is not None:
        if st.button("📥 Process & Load Book", use_container_width=True):
            with st.spinner("Processing PDF..."):
                # Save uploaded file to a temp location
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    num_pages, num_chunks = load_pdf_into_store(tmp_path, embedding_model)
                    st.markdown(
                        f'<div class="success-box">'
                        f'✅ <strong>{uploaded_file.name}</strong> loaded!<br>'
                        f'Pages: {num_pages} &nbsp;|&nbsp; Chunks: {num_chunks}'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
                finally:
                    os.unlink(tmp_path)

    st.divider()

    # Show collection info
    try:
        vs = get_vector_store(embedding_model)
        count = vs._collection.count()
        st.markdown(
            f'<div class="info-box">'
            f'📊 <strong>Knowledge Base</strong><br>'
            f'Total chunks stored: <strong>{count}</strong>'
            f'</div>',
            unsafe_allow_html=True
        )
    except Exception:
        st.markdown(
            '<div class="info-box">'
            '📊 <strong>Knowledge Base</strong><br>'
            'No documents loaded yet.'
            '</div>',
            unsafe_allow_html=True
        )


# ── Chat Interface ──
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your books..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                vs = get_vector_store(embedding_model)
                retriever = vs.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 5,
                        "fetch_k": 10,
                        "lambda_mult": 0.7
                    }
                )

                docs = retriever.invoke(prompt)

                context = ""
                for doc in docs:
                    context += doc.page_content + "\n\n"

                final_prompt = template.invoke({
                    "context": context,
                    "question": prompt
                })

                response = chat_model.invoke(final_prompt)
                answer = response.content

            except Exception as e:
                answer = f"⚠️ Error: {e}"

        st.markdown(answer)

    # Add assistant message to history
    st.session_state.messages.append({"role": "assistant", "content": answer})
