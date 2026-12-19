"""Fallback audit chain: hash-linked leaves, Ed25519-signed records, Merkle root.

Mirrors ``py_audit_chain.rs``: append() computes the leaf hash over
(previous_leaf_hash || leaf-with-empty-hash-field) and signs the hex string;
open() re-verifies every stored signature; replay() checks the hash chain.
The Merkle tree uses blake2b-256 pair hashing (same shape as the Rust blake3
tree).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import blake3_like, seed_key, verify_ed25519

_DEFAULT_LEAF = {
    "leaf_id": None, "skill_id": None, "tenant_id": "default",
    "admission_timestamp": "", "candidate_digest": "", "evidence_digest": "",
    "gate_results": {"g1_anchor_replay": "", "g2_model_integrity": "", "g3_locked_rules": "",
                     "g4_utility": "", "lg1_silent_error": "", "lg2_nonsense_refusal": "",
                     "lg3_determinism": "", "lg4_failure_ledger": ""},
    "formal_verification": "not_required", "risk_class": "C", "human_approval": "not_required",
    "quorum_signatures": [], "target_agent": None, "splice_point": "",
    "verdict": "pending_human", "previous_leaf_hash": "", "leaf_hash": "",
}


class PyAuditChain:
    def __init__(self, path: str, seed_hex: str):
        self.path = Path(path)
        self.seed_hex = seed_hex
        self.sk = seed_key(seed_hex)
        self.leaves: list[dict] = []
        self._load()

    @staticmethod
    def open(path: str, seed_hex: str) -> "PyAuditChain":
        return PyAuditChain(path, seed_hex)

    def seed_hex(self) -> str:
        return self.seed_hex

    def _load(self) -> None:
        if not self.path.exists():
            return
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            leaf = rec["leaf"]
            if not verify_ed25519(self.sk.verify_key.encode().hex(),
                                  leaf["leaf_hash"].encode(), bytes.fromhex(rec.get("signature", ""))):
                raise RuntimeError(f"audit chain open failed: signature invalid for leaf {leaf['leaf_hash'][:16]}")
            self.leaves.append(leaf)

    def _leaf_hash(self, prev: str, leaf: dict) -> str:
        body = dict(leaf)
        body["leaf_hash"] = ""
        return blake3_like(prev.encode() + json.dumps(body, sort_keys=True).encode()).hex()

    def append(self, leaf: dict) -> dict:
        l = dict(_DEFAULT_LEAF)
        for k, v in leaf.items():
            l[k] = v
        prev = self.leaves[-1]["leaf_hash"] if self.leaves else "genesis"
        l["previous_leaf_hash"] = prev
        l["leaf_hash"] = ""
        l.setdefault("admission_timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if l.get("leaf_id") is None:
            import uuid
            l["leaf_id"] = str(uuid.uuid4())
        if l.get("skill_id") is None:
            import uuid
            l["skill_id"] = str(uuid.uuid4())
        if l.get("target_agent") is None:
            import uuid
            l["target_agent"] = str(uuid.uuid4())
        h = self._leaf_hash(prev, l)
        l["leaf_hash"] = h
        self.leaves.append(l)
        sig = self.sk.sign(h.encode()).signature.hex()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"leaf": l, "signature": sig}) + "\n")
        return l

    def replay(self) -> bool:
        return self.replay_error() is None

    def replay_error(self):
        prev = "genesis"
        for leaf in self.leaves:
            if leaf["previous_leaf_hash"] != prev:
                return f"chain broken at leaf {leaf['leaf_hash']}"
            h = self._leaf_hash(prev, leaf)
            if h != leaf["leaf_hash"]:
                return f"leaf hash mismatch at {leaf['leaf_hash']}"
            prev = leaf["leaf_hash"]
        return None

    def len(self) -> int:
        return len(self.leaves)

    def has_admission(self, candidate_digest: str) -> bool:
        return any(l["candidate_digest"] == candidate_digest and l["verdict"] == "admitted"
                   for l in self.leaves)

    def merkle_root(self) -> str:
        if not self.leaves:
            return "00" * 32
        level = [bytes.fromhex(l["leaf_hash"]) for l in self.leaves]
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), 2):
                a = level[i]
                b = level[i + 1] if i + 1 < len(level) else a
                nxt.append(blake3_like(a + b))
            level = nxt
        return level[0].hex()

    def prove(self, leaf_hash: str):
        idx = next((i for i, l in enumerate(self.leaves) if l["leaf_hash"] == leaf_hash), None)
        if idx is None:
            return None
        level = [bytes.fromhex(l["leaf_hash"]) for l in self.leaves]
        siblings, i = [], idx
        while len(level) > 1:
            sib = level[i + 1] if i % 2 == 0 and i + 1 < len(level) else (level[i] if i % 2 == 0 else level[i - 1])
            siblings.append(sib.hex())
            nxt = []
            for j in range(0, len(level), 2):
                a = level[j]
                b = level[j + 1] if j + 1 < len(level) else a
                nxt.append(blake3_like(a + b))
            level = nxt
            i //= 2
        return {"leaf_index": idx, "siblings": siblings, "root": self.merkle_root()}

    def verify_proof(self, leaf_hash: str, proof: dict) -> bool:
        cur = bytes.fromhex(leaf_hash)
        i = proof["leaf_index"]
        for sib_hex in proof["siblings"]:
            sib = bytes.fromhex(sib_hex)
            pair = cur + sib if i % 2 == 0 else sib + cur
            cur = blake3_like(pair)
            i //= 2
        return cur.hex() == proof.get("root")
