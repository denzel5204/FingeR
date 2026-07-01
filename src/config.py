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

LOCAL_LLM_CHAT_COMPLETIONS_URL = os.getenv("LOCAL_LLM_CHAT_COMPLETIONS_URL", "")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "")
LOCAL_LLM_API_KEY = os.getenv("LOCAL_LLM_API_KEY", "")
LOCAL_LLM_PROVIDER = os.getenv("LOCAL_LLM_PROVIDER", "openai-compatible")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "deepvk/USER-bge-m3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "5000"))

SLOW_REQUEST_THRESHOLDS = {
    3: 25000,
    5: 35000,
    8: 60000,
}

KB_DATA_ROOT = PROJECT_ROOT / "data" / "knowledge_bases"
KB_VECTORSTORE_ROOT = PROJECT_ROOT / "vectorstore" / "knowledge_bases"


def kb_data_dir(kb_id: str) -> Path:
    return KB_DATA_ROOT / kb_id


def kb_raw_dir(kb_id: str) -> Path:
    return kb_data_dir(kb_id) / "raw"


def kb_processed_dir(kb_id: str) -> Path:
    return kb_data_dir(kb_id) / "processed"


def kb_reports_dir(kb_id: str) -> Path:
    return kb_data_dir(kb_id) / "reports"


def kb_vectorstore_dir(kb_id: str) -> Path:
    return KB_VECTORSTORE_ROOT / kb_id
