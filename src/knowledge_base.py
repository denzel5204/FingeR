"""Knowledge base configuration loader."""
import json
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

KB_CONFIG_DIR = PROJECT_ROOT / "config" / "knowledge_bases"
DEFAULT_KB_FILE = KB_CONFIG_DIR / "demo.json"


def load_knowledge_base(kb_path: Path | None = None) -> dict[str, Any]:
    """Load a knowledge base configuration from a JSON file.

    Args:
        kb_path: Path to the KB JSON file. Defaults to the demo KB config.

    Returns:
        Parsed config dict with keys: schema_version, id, name,
        description, sources.
    """
    if kb_path is None:
        kb_path = DEFAULT_KB_FILE
    if not kb_path.exists():
        raise FileNotFoundError(
            f"Knowledge base config not found: {kb_path}"
        )
    with open(kb_path, encoding="utf-8") as f:
        return json.load(f)


def available_knowledge_bases() -> list[Path]:
    """Return paths to available knowledge base JSON configs.

    Future helper for multi-knowledge-base support.
    Currently unused.
    """
    if not KB_CONFIG_DIR.exists():
        return []
    return sorted(KB_CONFIG_DIR.glob("*.json"))
