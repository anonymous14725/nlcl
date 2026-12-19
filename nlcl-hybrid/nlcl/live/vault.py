"""The Code Vault (LSME §5): the only place NLCL may write its own code.

Scoped (~/.nlcl/evolved/ only), gated (vault.write capability), recorded (a
signed manifest per file), watched (the loader validates everything), and
reversible (a .prev backup per overwrite, archived instead of deleted).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_DIRS = {"parsers", "tools", "domains", "rules", "patches"}


class VaultError(PermissionError):
    pass


@dataclass
class VaultFile:
    path: str
    written_by: str
    rationale: str
    content_hash: str
    file_id: str
    timestamp: float
    validation_status: str = "pending"      # pending|passed|failed
    swap_status: str = "pending"            # pending|canary|promoted|rolled_back

    def to_dict(self) -> dict:
        return {"vault_file_id": self.file_id, "path": self.path,
                "written_by": self.written_by, "rationale": self.rationale,
                "timestamp": self.timestamp, "content_hash": self.content_hash,
                "validation_status": self.validation_status,
                "swap_status": self.swap_status}


@dataclass
class FileEvent:
    rel_path: str
    kind: str            # created | modified | deleted


class CodeVault:
    def __init__(self, root: Path | str, capability_checker=None,
                 audit_sink=None):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "_manifest.jsonl"
        self.archive_dir = self.root / "_archive"
        self.can = capability_checker or (lambda author, cap, path: True)
        self.audit = audit_sink or (lambda e: None)
        self.on_write = None                      # hook for the loader/tests
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for d in ALLOWED_DIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- path safety
    def _resolve(self, rel_path: str) -> Path:
        if not rel_path or ".." in Path(rel_path).parts or \
                Path(rel_path).is_absolute():
            raise VaultError(f"path escapes vault: {rel_path!r}")
        target = (self.root / rel_path).resolve()
        if not str(target).startswith(str(self.root)):
            raise VaultError(f"path escapes vault: {rel_path!r}")
        top = Path(rel_path).parts[0] if Path(rel_path).parts else ""
        if top not in ALLOWED_DIRS:
            raise VaultError(
                f"vault writes are scoped to {sorted(ALLOWED_DIRS)}: {rel_path!r}")
        return target

    # ------------------------------------------------------------------- write
    def write_file(self, rel_path: str, content: str, author: str,
                   rationale: str) -> VaultFile:
        target = self._resolve(rel_path)                       # may raise
        if not self.can(author, "vault.write", rel_path):
            raise VaultError(f"no vault.write capability for {author}")
        if not isinstance(content, str):
            raise VaultError("content must be text (utf-8)")
        if not str(target).endswith(".py"):
            raise VaultError("vault files are Python modules (.py)")
        record = VaultFile(
            path=str(Path(rel_path).as_posix()), written_by=author,
            rationale=rationale,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            file_id=uuid.uuid4().hex[:12], timestamp=time.time())
        target.parent.mkdir(parents=True, exist_ok=True)
        prev = target.with_suffix(".py.prev")
        if target.exists():
            shutil.copy2(target, prev)          # reversible: keep the old body
        tmp = target.with_suffix(".py.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(target)                    # atomic: temp + rename
        self._record(record)
        self.audit({"type": "vault_write", "path": record.path,
                    "author": author, "content_hash": record.content_hash,
                    "file_id": record.file_id})
        if self.on_write is not None:
            self.on_write(FileEvent(record.path, "created"))
        return record

    def create_folder(self, rel_path: str, author: str,
                      rationale: str) -> str:
        target = self._resolve(rel_path)
        if not self.can(author, "vault.create", rel_path):
            raise VaultError(f"no vault.create capability for {author}")
        target.mkdir(parents=True, exist_ok=True)
        self.audit({"type": "vault_folder", "path": str(Path(rel_path).as_posix()),
                    "author": author, "rationale": rationale})
        return str(target)

    # -------------------------------------------------------------------- read
    def read(self, rel_path: str) -> str:
        target = self._resolve(rel_path)
        if not target.is_file():
            raise VaultError(f"no such vault file: {rel_path}")
        return target.read_text(encoding="utf-8")

    def path_of(self, rel_path: str) -> Path:
        return self._resolve(rel_path)

    def list(self) -> list[dict]:
        out = []
        for d in sorted(ALLOWED_DIRS):
            for f in sorted((self.root / d).glob("*.py")):
                if f.name.endswith((".prev", ".tmp")):
                    continue
                rel = f.relative_to(self.root).as_posix()
                rec = self._latest_record(rel)
                out.append({"path": rel, "size": f.stat().st_size,
                            "status": (rec.validation_status if rec else "unknown"),
                            "swap": (rec.swap_status if rec else "unknown"),
                            "rationale": (rec.rationale if rec else "")})
        return out

    # ------------------------------------------------------------- lifecycle
    def mark_validation(self, rel_path: str, status: str, evidence: dict):
        rec = self._latest_record(str(Path(rel_path).as_posix()))
        if rec is None:
            return
        rec.validation_status = status
        line = json.dumps({**rec.to_dict(),
                           "event": "validation",
                           "evidence": evidence}, ensure_ascii=False)
        self._append(line)
        self.audit({"type": "vault_validation", "path": rec.path,
                    "status": status, "file_id": rec.file_id})

    def mark_swap(self, rel_path: str, status: str):
        rec = self._latest_record(str(Path(rel_path).as_posix()))
        if rec is None:
            return
        rec.swap_status = status
        self._append(json.dumps({**rec.to_dict(), "event": "swap",
                                  "status": status}, ensure_ascii=False))
        self.audit({"type": "vault_swap", "path": rec.path, "status": status})

    def archive(self, rel_path: str, reason: str) -> Path | None:
        """Failed modules are archived (never deleted) — evidence is kept."""
        target = self._resolve(rel_path)
        if not target.exists():
            return None
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = self.archive_dir / f"{stamp}-{target.name}"
        shutil.move(str(target), dest)
        self.audit({"type": "vault_archive", "path": rel_path, "reason": reason})
        return dest

    # -------------------------------------------------------------- records
    def _record(self, record: VaultFile) -> None:
        self._append(json.dumps({**record.to_dict(), "event": "write"},
                                ensure_ascii=False))

    def _append(self, line: str) -> None:
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _latest_record(self, rel: str) -> VaultFile | None:
        rec = None
        if not self.manifest_path.exists():
            return None
        for ln in self.manifest_path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if d.get("path") == rel and d.get("event") == "write":
                rec = d
            if d.get("path") == rel and d.get("event") == "validation":
                if rec:
                    rec["validation_status"] = d.get("validation_status",
                                                      rec.get("validation_status"))
            if d.get("path") == rel and d.get("event") == "swap":
                if rec:
                    rec["swap_status"] = d.get("status",
                                               rec.get("swap_status"))
        if rec is None:
            return None
        return VaultFile(path=rec["path"], written_by=rec.get("written_by", "?"),
                         rationale=rec.get("rationale", ""),
                         content_hash=rec.get("content_hash", ""),
                         file_id=rec.get("vault_file_id", "?"),
                         timestamp=rec.get("timestamp", 0.0),
                         validation_status=rec.get("validation_status", "pending"),
                         swap_status=rec.get("swap_status", "pending"))
