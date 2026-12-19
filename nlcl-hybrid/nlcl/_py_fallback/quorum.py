"""Fallback quorum: PBFT-style vote collection with Ed25519 signature checks."""
from __future__ import annotations

import uuid

from . import seed_key, verify_ed25519


def keypair_hex(seed_hex: str) -> tuple[str, str]:
    sk = seed_key(seed_hex)
    return seed_hex, sk.verify_key.encode().hex()


def verify_vote(vote: dict, vk_hex: str) -> bool:
    msg = f"{vote['proposal_id']}|{vote['node_id']}|{vote['decision']}|{vote['digest']}".encode()
    return verify_ed25519(vk_hex, msg, bytes(vote["signature"]))


class PyQuorum:
    def __init__(self, node_id: str, peers: list, threshold: int, seed_hex: str):
        self.node_id = node_id
        self.peers = list(peers)
        self.threshold = int(threshold)
        self.sk = seed_key(seed_hex)
        self._peer_vks: dict[str, str] = {}
        self._pending: dict[str, list] = {}
        self._partition = "majority"

    def verifying_key_hex(self) -> str:
        return self.sk.verify_key.encode().hex()

    def node_id(self) -> str:
        return self.node_id

    def add_peer_verifier(self, peer_id: str, vk_hex: str) -> None:
        self._peer_vks[peer_id] = vk_hex

    def cast_vote(self, proposal_id: str, digest: str, decision: bool) -> dict:
        msg = f"{proposal_id}|{self.node_id}|{decision}|{digest}".encode()
        return {"proposal_id": proposal_id, "node_id": self.node_id,
                "decision": decision, "digest": digest,
                "signature": list(self.sk.sign(msg).signature)}

    def ingest_vote(self, vote: dict) -> dict:
        msg = f"{vote['proposal_id']}|{vote['node_id']}|{vote['decision']}|{vote['digest']}".encode()
        if vote["node_id"] != self.node_id:
            vk = self._peer_vks.get(vote["node_id"])
            if not vk or not verify_ed25519(vk, msg, bytes(vote["signature"])):
                raise RuntimeError("signature verification failed")
        if self._partition == "minority":
            raise RuntimeError("quorum error: minority partition cannot admit")
        pid = vote["proposal_id"]
        entry = self._pending.setdefault(pid, [])
        entry.append(vote)
        yes = sum(1 for v in entry if v["decision"])
        no = sum(1 for v in entry if not v["decision"])
        if yes >= self.threshold or no >= self.threshold:
            self._pending.pop(pid, None)
            return {"proposal_id": pid, "admitted": yes >= self.threshold,
                    "yes_votes": yes, "no_votes": no, "threshold": self.threshold,
                    "signers": [v["node_id"] for v in entry]}
        raise RuntimeError(f"quorum error: quorum not reached yet ({yes}/{self.threshold})")

    def set_partition(self, role: str) -> None:
        self._partition = role
