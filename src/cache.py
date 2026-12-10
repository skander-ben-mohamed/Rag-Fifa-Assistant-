"""Small persistent cache for full RAG responses.

Keys are built from the standalone (rewritten) question and every setting
that changes the answer, so a follow-up that rewrites to an earlier question
is served from cache too. Stored as JSON: easy to inspect, easy to delete.
"""
import hashlib
import json
import re
import threading
import time
from pathlib import Path

from src.config import CACHE_DIR, CACHE_MAX_ENTRIES, LLM_MODEL_NAME, MANIFEST_PATH


def _normalise(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip(" ?!.")


def _index_version() -> str:
    """Changes whenever the index is rebuilt, which invalidates old entries."""
    return str(MANIFEST_PATH.stat().st_mtime_ns) if MANIFEST_PATH.exists() else "none"


class QueryCache:
    def __init__(self, path: Path = CACHE_DIR / "query_cache.json", max_entries: int = CACHE_MAX_ENTRIES):
        self.path = path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = self._load()

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def make_key(question: str, *, top_k: int, mode: str, sources: list[str] | None) -> str:
        payload = json.dumps({
            "q": _normalise(question),
            "k": top_k,
            "mode": mode,
            "sources": sorted(sources or []),
            "llm": LLM_MODEL_NAME,
            "index": _index_version(),
        }, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def get(self, key: str) -> dict | None:
        entry = self._entries.get(key)
        return entry["value"] if entry else None

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._entries[key] = {"created": time.time(), "value": value}
            if len(self._entries) > self.max_entries:
                oldest = sorted(self._entries, key=lambda k: self._entries[k]["created"])
                for stale in oldest[: len(self._entries) - self.max_entries]:
                    del self._entries[stale]
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._entries = {}
            self.path.unlink(missing_ok=True)

    def __len__(self) -> int:
        return len(self._entries)
