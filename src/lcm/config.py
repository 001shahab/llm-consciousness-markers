"""Environment loading. Keys are read via python-dotenv and never printed or logged."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    load_dotenv(ROOT / ".env", override=False)
    # huggingface_hub reads HF_TOKEN; map our key name without ever echoing it.
    if os.environ.get("HUGGINGFACE_API_KEY") and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_API_KEY"]


def has_key(name: str) -> bool:
    return bool(os.environ.get(name))
