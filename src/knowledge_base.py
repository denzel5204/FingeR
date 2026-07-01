"""Knowledge base configuration loader."""
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeSource:
    id: str
    filename: str
    title: str
    source_type: str
    status: str
    size_bytes: int
    source_url: str | None
    chunk_count: int
    indexed: bool
    is_url: bool
    created_at: str
    extra: dict = field(default_factory=dict)

KB_CONFIG_DIR = PROJECT_ROOT / "config" / "knowledge_bases"
DEFAULT_KB_FILE = KB_CONFIG_DIR / "demo.json"


def normalize_knowledge_base_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a KB config with policy fields normalized.

    This is metadata-only. It does not enforce policy.
    Missing or invalid fields are defaulted safely.
    """
    normalized = dict(config)

    if "visibility" not in normalized:
        normalized["visibility"] = "unknown"
        logger.warning(
            "KB '%s' missing visibility; defaulting to 'unknown'",
            normalized.get("id", "?"),
        )
    elif normalized["visibility"] not in ("public", "private", "internal", "restricted"):
        logger.warning(
            "KB '%s' has invalid visibility '%s'; defaulting to 'unknown'",
            normalized.get("id", "?"),
            normalized["visibility"],
        )
        normalized["visibility"] = "unknown"

    if "llm_policy" not in normalized:
        normalized["llm_policy"] = {
            "allow_cloud": False,
            "allow_local": True,
        }
        logger.warning(
            "KB '%s' missing llm_policy; defaulting to cloud-disabled local-only policy",
            normalized.get("id", "?"),
        )
    elif not isinstance(normalized["llm_policy"], dict):
        normalized["llm_policy"] = {
            "allow_cloud": False,
            "allow_local": True,
        }
        logger.warning(
            "KB '%s' has invalid llm_policy; defaulting to cloud-disabled local-only policy",
            normalized.get("id", "?"),
        )
    else:
        policy = dict(normalized["llm_policy"])

        if "allow_cloud" not in policy:
            policy["allow_cloud"] = False
            logger.warning(
                "KB '%s' missing llm_policy.allow_cloud; defaulting to False",
                normalized.get("id", "?"),
            )
        elif not isinstance(policy["allow_cloud"], bool):
            logger.warning(
                "KB '%s' has non-boolean llm_policy.allow_cloud; defaulting safely",
                normalized.get("id", "?"),
            )
            policy["allow_cloud"] = False

        if "allow_local" not in policy:
            policy["allow_local"] = True
            logger.warning(
                "KB '%s' missing llm_policy.allow_local; defaulting to True",
                normalized.get("id", "?"),
            )
        elif not isinstance(policy["allow_local"], bool):
            logger.warning(
                "KB '%s' has non-boolean llm_policy.allow_local; defaulting safely",
                normalized.get("id", "?"),
            )
            policy["allow_local"] = True

        normalized["llm_policy"] = policy

    return normalized


def load_knowledge_base(kb_path: Path | None = None) -> dict[str, Any]:
    """Load and normalize a knowledge base configuration from a JSON file.

    Args:
        kb_path: Path to the KB JSON file. Defaults to the demo KB config.

    Returns:
        Normalized config dict with policy fields.
    """
    if kb_path is None:
        kb_path = DEFAULT_KB_FILE
    if not kb_path.exists():
        raise FileNotFoundError(
            f"Knowledge base config not found: {kb_path}"
        )
    with open(kb_path, encoding="utf-8") as f:
        config = json.load(f)
    return normalize_knowledge_base_config(config)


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
