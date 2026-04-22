import streamlit as st
import os
import time
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import Settings, PromptTemplate
import chromadb
from dotenv import load_dotenv
import os
load_dotenv()

# --- Config ---
CHROMA_DIR = "./chroma_db"
COLLECTION = "second_brain"
NOTES_DIR = "./notes"
EMBED_MODEL = "nomic-embed-text"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="MindVault", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #2d1b4e, #6b2d6b, #c45c8a, #e8875a);
    background-size: 400% 400%;
    animation: gradientShift 10s ease infinite;
    color: #ffffff;
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

section[data-testid="stSidebar"] {
    background: rgba(30, 10, 40, 0.85) !important;
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255,255,255,0.1);
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.sidebar-title {
    font-size: 1.3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e040fb, #ff4081);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}

.sidebar-subtitle {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.4) !important;
    margin-bottom: 16px;
}

.note-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    margin: 4px 0;
    border-radius: 10px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    font-size: 0.82rem;
    color: #cccccc !important;
    transition: all 0.2s ease;
}

.note-item:hover {
    background: rgba(255,255,255,0.15);
    border-color: rgba(228, 100, 180, 0.4);
}

.note-icon {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: rgba(228, 100, 180, 0.2);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    flex-shrink: 0;
}

.divider {
    height: 1px;
    background: rgba(255,255,255,0.1);
    margin: 14px 0;
}

.stat-row {
    display: flex;
    gap: 8px;
    margin: 10px 0;
}

.stat-card {
    flex: 1;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px;
    padding: 10px;
    text-align: center;
}

.stat-num {
    font-size: 1.3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #f9a8d4, #fcd34d);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.stat-lbl {
    font-size: 0.7rem;
    color: rgba(255,255,255,0.4);
}

.main-header {
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #ffffff, #fcd34d, #f9a8d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.welcome-card {
    background: rgba(255,255,255,0.12);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
}

.welcome-card h3 {
    margin: 0 0 6px 0;
    font-size: 1.2rem;
    color: #ffffff;
}

.welcome-card p {
    margin: 0;
    font-size: 0.88rem;
    color: rgba(255,255,255,0.6);
}

.user-bubble {
    display: flex;
    justify-content: flex-end;
    margin: 8px 0;
}

.user-bubble-inner {
    background: linear-gradient(135deg, #c45c8a, #e8875a);
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 70%;
    font-size: 0.9rem;
    line-height: 1.5;
    box-shadow: 0 4px 16px rgba(196, 92, 138, 0.4);
}

.ai-bubble {
    display: flex;
    justify-content: flex-start;
    margin: 8px 0;
    gap: 10px;
    align-items: flex-start;
}

.ai-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6b2d6b, #c45c8a);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    flex-shrink: 0;
    box-shadow: 0 0 12px rgba(196, 92, 138, 0.4);
}

.ai-bubble-inner {
    background: rgba(255,255,255,0.12);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.2);
    color: #ffffff;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    max-width: 70%;
    font-size: 0.9rem;
    line-height: 1.6;
}

.stChatInput textarea {
    background: rgba(255,255,255,0.9) !important;
    border: 1px solid rgba(255,255,255,0.4) !important;
    border-radius: 14px !important;
    color: #1a1a1a !important;
    backdrop-filter: blur(8px) !important;
}

.stChatInput textarea:focus {
    border-color: rgba(228, 100, 180, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(228, 100, 180, 0.2) !important;
}

div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #6b2d6b, #c45c8a) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stChatMessage {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
</style>
""", unsafe_allow_html=True)

# --- Load index ---
@st.cache_resource
def load_query_engine():
    Settings.llm = Groq(model=LLM_MODEL, api_key=GROQ_API_KEY)
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
    prompt = PromptTemplate(
        "You are MindVault, a helpful personal assistant for an AI and Data Science student named Durga. "
        "Answer the question using only the notes below. "
        "Be short, clear and direct. Use bullet points if needed.\n\n"
        "Notes:\n{context_str}\n\n"
        "Question: {query_str}\n\n"
        "Answer:"
    )
    retriever = VectorIndexRetriever(index=index, similarity_top_k=3)
    synthesizer = get_response_synthesizer(text_qa_template=prompt)
    return RetrieverQueryEngine(retriever=retriever, response_synthesizer=synthesizer)

def get_notes():
    notes = []
    if os.path.exists(NOTES_DIR):
        for f in os.listdir(NOTES_DIR):
            if f.endswith((".md", ".txt", ".pdf", ".docx")):
                notes.append(f)
    return notes

# --- Sidebar ---
with st.sidebar:
    st.markdown("<div class='sidebar-title'>🧠 MindVault</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-subtitle'>Durga's Personal AI Brain ✨</div>", unsafe_allow_html=True)
    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    notes = get_notes()
    msg_count = len(st.session_state.get("messages", []))

    st.markdown(f"""
        <div class='stat-row'>
            <div class='stat-card'>
                <div class='stat-num'>{len(notes)}</div>
                <div class='stat-lbl'>Notes</div>
            </div>
            <div class='stat-card'>
                <div class='stat-num'>{msg_count}</div>
                <div class='stat-lbl'>Messages</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.78rem;color:rgba(255,255,255,0.4);font-weight:600;letter-spacing:1px;margin-bottom:8px;'>MY NOTES</p>", unsafe_allow_html=True)

    for note in notes:
        icon = "📄" if note.endswith(".txt") else "📝" if note.endswith(".md") else "📕" if note.endswith(".pdf") else "📘"
        st.markdown(f"""
            <div class='note-item'>
                <div class='note-icon'>{icon}</div>
                <span>{note}</span>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main ---
st.markdown("<p class='main-header'>🧠 MindVault</p>", unsafe_allow_html=True)

st.markdown("""
    <div class='welcome-card'>
        <h3>Hey Durga! ✨</h3>
        <p>Your personal AI brain is ready. Ask me anything from your notes — ML concepts, college schedule, project ideas, study tips and more.</p>
    </div>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f"""
            <div class='user-bubble'>
                <div class='user-bubble-inner'>{message['content']}</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class='ai-bubble'>
                <div class='ai-avatar'>🧠</div>
                <div class='ai-bubble-inner'>{message['content']}</div>
            </div>
        """, unsafe_allow_html=True)

if question := st.chat_input("Ask MindVault anything..."):
    st.session_state.messages.append({"role": "user", "content": question})
    st.markdown(f"""
        <div class='user-bubble'>
            <div class='user-bubble-inner'>{question}</div>
        </div>
    """, unsafe_allow_html=True)

    with st.spinner(""):
        query_engine = load_query_engine()
        response = query_engine.query(question)
        answer = str(response)

    placeholder = st.empty()
    typed = ""
    for char in answer:
        typed += char
        placeholder.markdown(f"""
            <div class='ai-bubble'>
                <div class='ai-avatar'>🧠</div>
                <div class='ai-bubble-inner'>{typed}▌</div>
            </div>
        """, unsafe_allow_html=True)
        time.sleep(0.01)

    placeholder.markdown(f"""
        <div class='ai-bubble'>
            <div class='ai-avatar'>🧠</div>
            <div class='ai-bubble-inner'>{answer}</div>
        </div>
    """, unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": answer})