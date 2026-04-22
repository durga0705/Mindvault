from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import Settings
import chromadb

# --- Config ---
NOTES_DIR = "./notes"
CHROMA_DIR = "./chroma_db"
COLLECTION = "second_brain"
from dotenv import load_dotenv
import os
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"

# --- Tell LlamaIndex to use Groq + Ollama embeddings ---
Settings.llm = Groq(model=LLM_MODEL, api_key=GROQ_API_KEY)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# --- Load your notes (all file types) ---
print("Loading notes...")
documents = SimpleDirectoryReader(
    NOTES_DIR,
    recursive=True,
    required_exts=[".md", ".txt", ".pdf", ".docx"],
).load_data()
print(f"Loaded {len(documents)} files")

# --- Chunk them ---
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
nodes = splitter.get_nodes_from_documents(documents)
print(f"Created {len(nodes)} chunks")

# --- Connect to ChromaDB (fresh start every time) ---
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

try:
    chroma_client.delete_collection(COLLECTION)
    print("Cleared old index")
except:
    pass

chroma_collection = chroma_client.get_or_create_collection(COLLECTION)
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# --- Embed + store ---
print("Embedding and storing...")
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    show_progress=True,
)
print("Done! Your second brain is indexed.")
print(f"Total files processed: {len(documents)}")