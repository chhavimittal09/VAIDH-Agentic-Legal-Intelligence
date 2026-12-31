"""
Persistent memory store with session support and visibility enforcement.
Supports read/write, compression stubs and experiential lessons.
"""
import json, os, copy, hashlib
from pathlib import Path
from datetime import datetime


class MemoryStore:
    """
    Layered memory store:
      - short_term: current session key-value facts
      - long_term:  persisted facts with provenance
      - lessons:    experiential lessons from past runs
    """

    def __init__(self, path: str | None = None):
        self._short: dict = {}
        self._long: dict = {}
        self._lessons: list[dict] = []
        self._path = Path(path) if path else None
        if self._path and self._path.exists():
            self._load()

    # ---------------------------------------------------------------- read/write

    def set(self, key: str, value, source: str = "", visibility: str = "team_internal") -> None:
        entry = {
            "value": value,
            "source": source,
            "visibility": visibility,
            "ts": datetime.utcnow().isoformat(),
        }
        self._short[key] = entry
        self._long[key] = entry

    def get(self, key: str, actor_visibility: list | None = None) -> object:
        entry = self._long.get(key) or self._short.get(key)
        if not entry:
            return None
        if actor_visibility:
            if entry.get("visibility", "team_internal") not in actor_visibility:
                return None  # access denied silently
        return entry["value"]

    def delete(self, key: str) -> None:
        self._short.pop(key, None)
        self._long.pop(key, None)

    def all_keys(self, actor_visibility: list | None = None) -> dict:
        result = {}
        for k, v in self._long.items():
            if actor_visibility and v.get("visibility", "team_internal") not in actor_visibility:
                continue
            result[k] = v["value"]
        return result

    # scalar projection for benchmark
    def scalar_snapshot(self) -> dict:
        return {k: v["value"] for k, v in self._long.items()}

    # ---------------------------------------------------------------- lessons

    def add_lesson(self, lesson: str, source_case: str = "", tags: list | None = None) -> None:
        self._lessons.append({
            "text": lesson,
            "source": source_case,
            "tags": tags or [],
            "ts": datetime.utcnow().isoformat(),
        })

    def get_lessons(self, tag: str | None = None) -> list:
        if tag:
            return [l for l in self._lessons if tag in l.get("tags", [])]
        return list(self._lessons)

    # ---------------------------------------------------------------- compression

    def compress(self, max_tokens: int = 500) -> dict:
        """
        Naive compression: keep the N most recently set keys that fit.
        Returns a summary dict.
        """
        items = sorted(self._long.items(), key=lambda x: x[1].get("ts", ""), reverse=True)
        kept = {}
        total = 0
        for k, v in items:
            size = len(str(v["value"]))
            if total + size > max_tokens * 4:
                break
            kept[k] = v["value"]
            total += size
        return kept

    # ---------------------------------------------------------------- persistence

    def save(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump({"long": self._long, "lessons": self._lessons}, f, indent=2)

    def _load(self) -> None:
        with open(self._path) as f:
            data = json.load(f)
        self._long = data.get("long", {})
        self._lessons = data.get("lessons", [])
