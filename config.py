"""Centralized configuration, paths, and secrets resolution for SecondSelf.

Resolution precedence for configuration values:
1. ``st.secrets`` (guarded so CLI usage outside Streamlit never fails)
2. Environment variables (including ``.env`` loaded via ``python-dotenv``)
3. Sensible defaults defined in DOCS/ARCHITECTURE.MD
"""

from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
RAW_DIR: Path = BASE_DIR / "raw"
RAW_ASSETS_DIR: Path = RAW_DIR / "assets"
WIKI_DIR: Path = BASE_DIR / "wiki"
CACHE_DIR: Path = BASE_DIR / ".cache"
GRAPH_PATH: Path = BASE_DIR / "graph.json"

EMBEDDINGS_PATH: Path = CACHE_DIR / "embeddings.npy"
EMBEDDINGS_META_PATH: Path = CACHE_DIR / "embeddings_meta.json"

# ---------------------------------------------------------------------------
# Canonical PARA Constants (CONVENTIONS.MD Section 3.3)
# ---------------------------------------------------------------------------
PARA_CATEGORIES: tuple[str, ...] = ("Projects", "Areas", "Resources", "Archives")

PARA_COLORS: dict[str, str] = {
    "Projects": "#FF6B6B",
    "Areas": "#4ECDC4",
    "Resources": "#7C83FD",
    "Archives": "#94A3B8",
}

WIKI_CATEGORY_DIRS: dict[str, Path] = {
    category: WIKI_DIR / category for category in PARA_CATEGORIES
}

# ---------------------------------------------------------------------------
# Default Configuration Values (ARCHITECTURE.MD Section 6)
# ---------------------------------------------------------------------------
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-120b"
DEFAULT_GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-20b"
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD: float = 0.45
DEFAULT_MAX_LINKS_PER_NOTE: int = 5
DEFAULT_RAG_TOP_K: int = 5
DEFAULT_RAG_MIN_SCORE: float = 0.25


def ensure_directories() -> None:
    """Create all required data and cache directories if they do not exist."""
    required_dirs = [
        RAW_DIR,
        RAW_ASSETS_DIR,
        WIKI_DIR,
        *WIKI_CATEGORY_DIRS.values(),
        CACHE_DIR,
    ]
    for directory in required_dirs:
        directory.mkdir(parents=True, exist_ok=True)


def _get_from_streamlit_secrets(key: str) -> Any | None:
    """Return *key* from ``st.secrets`` when Streamlit is loaded, else ``None``."""
    try:
        st = sys.modules.get("streamlit")
        if st is None:
            return None
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        # Outside a Streamlit runtime or when secrets.toml is absent, fall back silently.
        return None
    return None


def get_setting(key: str, default: Any = None) -> Any:
    """Resolve *key* via ``st.secrets`` -> ``os.environ`` -> *default*."""
    secret_val = _get_from_streamlit_secrets(key)
    if secret_val is not None:
        if not isinstance(secret_val, str) or secret_val.strip() != "":
            return secret_val

    env_val = os.environ.get(key)
    if env_val is not None and env_val.strip() != "":
        return env_val

    return default


def _parse_float(
    key: str,
    default: float,
    min_val: float,
    max_val: float,
) -> float:
    """Parse and clamp a float setting, falling back to *default* if malformed."""
    raw = get_setting(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid float for %s (%r); falling back to default %s.",
            key,
            raw,
            default,
        )
        return default

    if math.isnan(value) or math.isinf(value):
        logger.warning(
            "Non-finite float for %s (%r); falling back to default %s.",
            key,
            raw,
            default,
        )
        return default

    if value < min_val or value > max_val:
        clamped = min(max(value, min_val), max_val)
        logger.warning(
            "%s=%s out of range [%s, %s]; clamping to %s.",
            key,
            value,
            min_val,
            max_val,
            clamped,
        )
        return clamped

    return value


def _parse_int(
    key: str,
    default: int,
    min_val: int,
    max_val: int | None = None,
) -> int:
    """Parse and clamp an int setting, falling back to *default* if malformed."""
    raw = get_setting(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "Invalid integer for %s (%r); falling back to default %s.",
            key,
            raw,
            default,
        )
        return default

    if value < min_val or (max_val is not None and value > max_val):
        clamped = max(value, min_val)
        if max_val is not None:
            clamped = min(clamped, max_val)
        logger.warning(
            "%s=%s out of bounds; clamping to %s.",
            key,
            value,
            clamped,
        )
        return clamped

    return value


def get_groq_api_key() -> str:
    """Return the resolved Groq API key, or an empty string if unconfigured."""
    return str(get_setting("GROQ_API_KEY", "")).strip()


def require_groq_api_key() -> str:
    """Return the Groq API key or raise a clear configuration error if missing."""
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Set it in .env, environment variables, "
            "or .streamlit/secrets.toml before running classification or Q&A."
        )
    return api_key


# ---------------------------------------------------------------------------
# Module Initialization
# ---------------------------------------------------------------------------
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
ensure_directories()

GROQ_API_KEY: str = get_groq_api_key()
GROQ_MODEL: str = str(get_setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)).strip()
GROQ_FALLBACK_MODEL: str = str(
    get_setting("GROQ_FALLBACK_MODEL", DEFAULT_GROQ_FALLBACK_MODEL)
).strip()
EMBEDDING_MODEL: str = str(
    get_setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
).strip()
SIMILARITY_THRESHOLD: float = _parse_float(
    "SIMILARITY_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD, 0.0, 1.0
)
MAX_LINKS_PER_NOTE: int = _parse_int(
    "MAX_LINKS_PER_NOTE", DEFAULT_MAX_LINKS_PER_NOTE, 1
)
RAG_TOP_K: int = _parse_int("RAG_TOP_K", DEFAULT_RAG_TOP_K, 1)
RAG_MIN_SCORE: float = _parse_float(
    "RAG_MIN_SCORE", DEFAULT_RAG_MIN_SCORE, 0.0, 1.0
)
