import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", PROJECT_ROOT / "src" / "data" / "chroma"))
KNOWLEDGE_BASE_DIR = Path(
    os.getenv("KNOWLEDGE_BASE_DIR", PROJECT_ROOT / "src" / "knowledge_base")
)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "localbrain_knowledge")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")