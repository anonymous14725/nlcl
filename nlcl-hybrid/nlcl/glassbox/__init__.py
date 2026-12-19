"""The Glass Box facade — Layer 7 (v9.0 §3, Layer 7).

Makes the autonomous "unconscious" visible and auditable:
  TensorStateViewer   — the live tensor state (brain metrics, coordination
                        clusters, sim tensors) as one snapshot
  NeuralTrace         — circuit tracing: which evidence-circuits fired for
                        each autonomous decision, in human-readable form
  CommandLog          — every autonomous command in a hash-linked log with
                        a Merkle root (the audit chain stays the signed
                        source of truth; this is its readable twin)

The facade `GlassBox.snapshot()` is what /api/v9 and :glass render.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


class CommandLog:
    """Hash-linked log of autonomous commands with a Merkle root."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.leaves: list[dict] = []
        if self.path and self.path.exists():
            for ln in self.path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self.leaves.append(json.loads(ln))

    def append(self, command: str, origin: str = "agent",
              meta: dict | None = None) -> dict:
        prev = self.leaves[-1]["hash"] if self.leaves else "0" * 16
        rec = {"command": command, "origin": origin,
               "meta": meta or {}, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "prev": prev}
        body = json.dumps({k: rec[k] for k in sorted(rec)}, sort_keys=True)
        rec["hash"] = hashlib.blake2b(body.encode(),
                                      digest_size=16).hexdigest()
        self.leaves.append(rec)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def merkle_root(self) -> str:
        if not self.leaves:
            return "0" * 16
        level = [bytes.fromhex(l["hash"]) for l in self.leaves]
        while len(level) > 1:
            if len(level) % 2:
                level.append(level[-1])
            level = [hashlib.blake2b(level[i] + level[i + 1],
                                     digest_size=16).digest()
                     for i in range(0, len(level), 2)]
        return level[0].hex()

    def verify(self) -> bool:
        prev = "0" * 16
        for l in self.leaves:
            if l["prev"] != prev:
                return False
            body = json.dumps({k: l[k] for k in
                               ("command", "origin", "meta", "ts", "prev")},
                              sort_keys=True)
            h = hashlib.blake2b(body.encode(), digest_size=16).hexdigest()
            if h != l["hash"]:
                return False
            prev = l["hash"]
        return True

    def replay(self) -> list[str]:
        out = []
        for i, l in enumerate(self.leaves):
            out.append(f"[{i:03d}] {l['ts']} {l['origin']:8} {l['command']}")
        out.append(f"merkle_root={self.merkle_root()} "
                   f"verified={self.verify()}")
        return out


class NeuralTrace:
    """Circuit tracing: the 'unconscious' reasoning behind decisions.

    Each record maps decision -> activated circuits (evidence paths with
    weights), so the user sees WHY the network chose what it chose —
    the interpretability artefact of v9.0 §3 Layer 7.
    """

    def __init__(self):
        self.circuits: list[dict] = []

    def record(self, decision: str, activations: dict[str, float],
               note: str = "") -> dict:
        rec = {"decision": decision,
               "activations": {k: round(v, 4)
                               for k, v in sorted(activations.items(),
                                                  key=lambda kv: -kv[1])},
               "note": note,
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.circuits.append(rec)
        return rec

    def top(self, n: int = 5) -> list[dict]:
        return self.circuits[-n:]

    def render(self, n: int = 5) -> list[str]:
        out = [f"neural trace ({len(self.circuits)} decisions traced):"]
        for rec in self.top(n):
            out.append(f"  {rec['ts']} decision: {rec['decision']}")
            for name, w in list(rec["activations"].items())[:4]:
                bar = "█" * int(max(0.0, min(1.0, w)) * 10)
                out.append(f"      {name:<28} {w:+.3f} {bar}")
            if rec["note"]:
                out.append(f"      note: {rec['note']}")
        return out


class TensorStateViewer:
    """The live tensor state of the whole system, as one snapshot."""

    def __init__(self):
        self.sources: dict[str, object] = {}

    def attach(self, name: str, provider) -> None:
        """provider: callable() -> dict"""
        self.sources[name] = provider

    def snapshot(self) -> dict:
        snap: dict = {}
        for name, provider in sorted(self.sources.items()):
            try:
                snap[name] = provider()
            except Exception as e:                          # noqa: BLE001
                snap[name] = {"error": f"{type(e).__name__}: {e}"}
        snap["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return snap

    def render(self) -> list[str]:
        out = [f"tensor state @ {time.strftime('%H:%M:%S')}"]
        for name, data in self.snapshot().items():
            if name == "ts":
                continue
            out.append(f"  [{name}] {json.dumps(data, ensure_ascii=False, default=str)[:160]}")
        return out


class GlassBox:
    """One facade for the three visibility surfaces + kernel + oversight."""

    def __init__(self, home: Path | None = None):
        home = Path(home) if home else Path(".nlcl")
        home.mkdir(parents=True, exist_ok=True)
        self.commands = CommandLog(home / "glassbox-commands.jsonl")
        self.neural = NeuralTrace()
        self.tensors = TensorStateViewer()

    def snapshot(self) -> dict:
        return {
            "tensor_state": self.tensors.snapshot(),
            "neural_trace": self.neural.top(10),
            "command_log": {
                "entries": len(self.commands.leaves),
                "merkle_root": self.commands.merkle_root(),
                "verified": self.commands.verify(),
                "tail": self.commands.replay()[-6:],
            },
        }

    def render(self) -> list[str]:
        out = list(self.tensors.render())
        out += ["", *self.neural.render()]
        out += ["", *self.commands.replay()[-7:]]
        return out
