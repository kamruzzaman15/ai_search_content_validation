from __future__ import annotations
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_write_text(path: Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class JsonlStore:
    def __init__(self, path: Path, key_fields=("key",)):
        self.path = Path(path)
        self.key_fields = tuple(key_fields)
        self.latest = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.latest[self.key(row)] = row
                except (ValueError, KeyError, TypeError):
                    continue

    def key(self, row):
        return tuple(row[field] for field in self.key_fields)

    def effective(self, key):
        return self.latest.get(tuple(key) if isinstance(key, (tuple, list)) else (key,))

    def needs_work(self, key, retry_policy="retryable"):
        row = self.effective(key)
        if not row:
            return True
        if retry_policy == "all" and row.get("status") != "ok":
            return True
        return row.get("status") == "error" and retry_policy != "none" and row.get("attempts", 0) < 3

    def append(self, row):
        row = dict(row)
        old = self.latest.get(self.key(row))
        row.setdefault("attempts", (0 if old and old.get("status") == "ok" else
                                    (old or {}).get("attempts", 0)) + 1)
        if row.get("status") == "error" and row["attempts"] >= 3:
            row["status"] = "exhausted"
        row.setdefault("started_at", now())
        row.setdefault("finished_at", now())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.latest[self.key(row)] = row
        return row
