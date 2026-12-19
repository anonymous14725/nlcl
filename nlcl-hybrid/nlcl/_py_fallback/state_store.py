"""Fallback state store: append-only JSONL streams + snapshots + content hashes."""
from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path


class PyStream:
    def __init__(self, path: Path, agent_id: str, tenant_id: str):
        self.path = path
        self.agent_id = agent_id
        self.tenant_id = tenant_id
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def append(self, payload: bytes) -> dict:
        h = hashlib.sha256(payload).hexdigest()
        lines = [ln for ln in self.path.read_text().splitlines() if ln.strip()]
        seq = len(lines)
        rec = {"seq": seq, "agent_id": self.agent_id, "tenant_id": self.tenant_id,
               "content_hash": h, "payload": base64.b64encode(payload).decode(),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return {"seq": seq, "content_hash": h}

    def read_all(self) -> list[dict]:
        out = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            payload = base64.b64decode(rec.get("payload", ""))
            if hashlib.sha256(payload).hexdigest() != rec.get("content_hash"):
                raise RuntimeError(
                    f"state store error: corruption detected at seq {rec.get('seq')}: content hash mismatch")
            out.append({"seq": rec.get("seq", 0), "content_hash": rec.get("content_hash", ""),
                        "payload": payload})
        return out


class PyStateStore:
    def __init__(self, base_dir: str):
        self.base = Path(base_dir)

    def open_stream(self, agent_id: str, tenant_id: str) -> PyStream:
        return PyStream(self.base / tenant_id / f"{agent_id}.jsonl", agent_id, tenant_id)

    def open_streams(self) -> list[str]:
        return []

    def close_stream(self, agent_id: str) -> None:
        pass


class PySnapshotManager:
    def __init__(self, dir: str):
        self.dir = Path(dir)

    def save(self, snapshot: dict) -> str:
        self.dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256((str(snapshot.get("content_hash", "")) +
                                 str(snapshot.get("created_at", ""))).encode()).hexdigest()
        path = self.dir / f"{snapshot.get('agent_id')}-{digest[:16]}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        tmp.replace(path)
        return str(path)

    def load(self, agent_id: str):
        if not self.dir.exists():
            return None
        best, best_seq = None, -1
        for p in self.dir.glob(f"{agent_id}-*.json"):
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
                if s.get("seq", 0) > best_seq:
                    best, best_seq = s, s.get("seq", 0)
            except (OSError, ValueError):
                continue
        return best
