from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.llms.groq import Groq
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import Settings, PromptTemplate
import chromadb

# --- Config ---
CHROMA_DIR = "./chroma_db"
COLLECTION = "second_brain"
EMBED_MODEL = "nomic-embed-text"
from dotenv import load_dotenv
import os
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"

# --- Tell LlamaIndex to use Groq + Ollama embeddings ---
Settings.llm = Groq(model=LLM_MODEL, api_key=GROQ_API_KEY)
Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL)

# --- Load the existing index ---
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
chroma_collection = chroma_client.get_or_create_collection(COLLECTION)
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_vector_store(
    vector_store,
    storage_context=storage_context,
)

# --- Better prompt ---
prompt = PromptTemplate(
    "You are a helpful personal assistant for an AI and Data Science student. "
    "Answer the question using only the notes below. "
    "Be short, clear and direct. Use bullet points if needed.\n\n"
    "Notes:\n{context_str}\n\n"
    "Question: {query_str}\n\n"
    "Answer:"
)

# --- Build query engine ---
retriever = VectorIndexRetriever(index=index, similarity_top_k=3)
synthesizer = get_response_synthesizer(text_qa_template=prompt)
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    response_synthesizer=synthesizer,
)

print("Your second brain is ready! Type 'exit' to quit.\n")

while True:
    question = input("Ask a question: ")
    if question.lower() == "exit":
        break
    response = query_engine.query(question)
    print(f"\nAnswer: {response}\n")