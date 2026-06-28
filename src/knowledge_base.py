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


def resolve_knowledge_base_path(
    kb_name: str | None = None,
    kb_file: Path | None = None,
) -> Path:
    """Resolve a knowledge base config path from a name or file path.

    Args:
        kb_name: Short name of a KB config in KB_CONFIG_DIR
                 (e.g. "demo" → "demo.json").
        kb_file: Direct path to a KB JSON file.

    Returns:
        Resolved absolute Path to the KB JSON file.

    Raises:
        FileNotFoundError: If the resolved path does not exist.
    """
    if kb_file is not None:
        path = Path(kb_file).resolve()
    elif kb_name is not None:
        path = (KB_CONFIG_DIR / f"{kb_name}.json").resolve()
    else:
        path = DEFAULT_KB_FILE.resolve()

    if not path.exists():
        available = available_knowledge_bases()
        if available:
            names = ", ".join(p.stem for p in available)
            msg = (
                f"Knowledge base config not found: {path}\n"
                f"Available: {names}"
            )
        else:
            msg = f"Knowledge base config not found: {path}"
        raise FileNotFoundError(msg)

    return path


def available_knowledge_bases() -> list[Path]:
    """Return paths to available knowledge base JSON configs.

    Future helper for multi-knowledge-base support.
    """
    if not KB_CONFIG_DIR.exists():
        return []
    return sorted(KB_CONFIG_DIR.glob("*.json"))
