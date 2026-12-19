"""Layer 0 — Boot & Recovery: TOML config loading with profile inheritance."""
from __future__ import annotations

import tomllib
from pathlib import Path

from ..shared.models import BootConfig

_DEFAULTS = {
    "low": {"tier": "low"},
    "mid": {"tier": "mid"},
    "high": {"tier": "high"},
    "max": {"tier": "max"},
}


def load_config(path: Path) -> BootConfig:
    """Load a config TOML over the profile defaults; fail-closed on bad TOML."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    section = dict(raw.get("nlcl", raw))
    profile = str(section.get("profile", "mid"))
    merged: dict = {}
    merged.update(_DEFAULTS.get(profile, {}))
    merged.update(section)
    known = set(BootConfig.__dataclass_fields__)
    cfg = BootConfig(**{k: v for k, v in merged.items() if k in known})
    cfg.profile = profile
    return cfg


def write_default_configs(dir_path: Path) -> list[Path]:
    """Materialise the five shipped profiles (default/low/mid/high/max).

    The signing key is EMPTY in every shipped profile: boot generates
    or loads the per-install key file in <home>/secrets/ (see
    nlcl/boot/secrets.py).  A key must never ship with the repo."""
    dir_path.mkdir(parents=True, exist_ok=True)
    base = """[nlcl]
node_id = "nlcl-node-1"
audit_chain_path = ".nlcl/audit.jsonl"
# per-install root of trust: boot manages <home>/secrets/audit_signing_key.hex
audit_signing_key_hex = ""
quorum_threshold = 2
state_dir = ".nlcl/state"
home = ".nlcl"
profile = "{profile}"
tier = "{tier}"
llm_backend = "{llm}"
auto_distill = {distill}
"""
    out = []
    profiles = {"default": ("mid", "off", "false"), "low": ("low", "off", "false"),
                 "mid": ("mid", "off", "false"), "high": ("high", "mock", "false"),
                 "max": ("max", "mock", "true")}
    for name, (tier, llm, distill) in profiles.items():
        p = dir_path / f"{name}.toml"
        p.write_text(base.format(profile=name, tier=tier, llm=llm, distill=distill), encoding="utf-8")
        out.append(p)
    return out
