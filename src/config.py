import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / os.getenv("DATA_RAW_DIR", "data/raw")
DATA_PROCESSED_DIR = PROJECT_ROOT / os.getenv("DATA_PROCESSED_DIR", "data/processed")
VECTORSTORE_DIR = PROJECT_ROOT / os.getenv("VECTORSTORE_DIR", "vectorstore")

OPENMODEL_API_KEY = os.getenv("OPENMODEL_API_KEY")
OPENMODEL_MODEL = os.getenv("OPENMODEL_MODEL", "deepseek-v4-flash")
OPENMODEL_BASE_URL = os.getenv("OPENMODEL_BASE_URL", "https://api.openmodel.ai")
OPENMODEL_CHAT_COMPLETIONS_URL = os.getenv(
    "OPENMODEL_CHAT_COMPLETIONS_URL",
    f"{OPENMODEL_BASE_URL.rstrip('/')}/v1/chat/completions",
)

LLM_API_KEY = os.getenv("LLM_API_KEY") or OPENMODEL_API_KEY
LLM_MODEL = os.getenv("LLM_MODEL", OPENMODEL_MODEL)
LLM_CHAT_COMPLETIONS_URL = os.getenv(
    "LLM_CHAT_COMPLETIONS_URL",
    f"{OPENMODEL_BASE_URL.rstrip('/')}/v1/chat/completions",
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "deepvk/USER-bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "5000"))
