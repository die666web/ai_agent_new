from __future__ import annotations

import hashlib
import json
from pathlib import Path


_DEFAULT_STORE: dict = {
    "formula_hashes": [],
    "used_primary_functions": {},
}


def load_fingerprint_store(path: str) -> dict:
    """Load fingerprint store from JSON file. Creates default if missing."""
    p = Path(path)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_DEFAULT_STORE, indent=2), encoding="utf-8")
        return {k: (list(v) if isinstance(v, list) else dict(v)) for k, v in _DEFAULT_STORE.items()}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {k: (list(v) if isinstance(v, list) else dict(v)) for k, v in _DEFAULT_STORE.items()}
        # Ensure all keys exist
        for key, default_val in _DEFAULT_STORE.items():
            if key not in data:
                data[key] = list(default_val) if isinstance(default_val, list) else dict(default_val)
        return data
    except (json.JSONDecodeError, OSError):
        return {k: (list(v) if isinstance(v, list) else dict(v)) for k, v in _DEFAULT_STORE.items()}


def save_fingerprint_store(path: str, store: dict) -> None:
    """Save fingerprint store to JSON file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")


def is_formula_duplicate(formula: str, store: dict) -> bool:
    """Return True if the exact formula hash has been seen before."""
    fp = hashlib.md5(formula.strip().encode()).hexdigest()[:12]
    return fp in store.get("formula_hashes", [])


def register_formula(formula: str, store: dict) -> str:
    """Add a formula fingerprint to the store. Returns the fingerprint."""
    fp = hashlib.md5(formula.strip().encode()).hexdigest()[:12]
    if fp not in store["formula_hashes"]:
        store["formula_hashes"].append(fp)
    return fp
