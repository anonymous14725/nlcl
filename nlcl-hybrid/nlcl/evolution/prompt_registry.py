"""Prompt registry: versioned prompts, offline-first, no secrets."""
from __future__ import annotations

REGISTRY = {
    "translate_intent": {
        "version": "v5.3-1",
        "body": ("You are a schema-constrained intent translator. Reply ONLY with JSON: "
                 '{"ops": [...]}. Use only the locked vocabulary provided.'),
    },
    "propose_rule": {
        "version": "v6-1",
        "body": ("You propose ONE small vocabulary or rule refinement. Reply ONLY with JSON: "
                 '{"word": ..., "token": ...}.'),
    },
    "propose_meaning": {
        "version": "v5.3-1",
        "body": "You extend the vocabulary of NLCL. Atomic tokens: {tokens}.",
    },
    "debug_diagnosis": {
        "version": "v6-1",
        "body": "Given an anomaly event, propose the most likely root cause as JSON.",
    },
}


def get(name: str) -> dict:
    entry = REGISTRY.get(name)
    if not entry:
        raise KeyError(f"unknown prompt '{name}' (known: {', '.join(REGISTRY)})")
    return {"name": name, **entry}


def render(name: str, **fields) -> str:
    body = get(name)["body"]
    for k, v in fields.items():
        body = body.replace("{" + k + "}", str(v))
    return body


def list_prompts() -> list[dict]:
    return [{"name": n, "version": e["version"]} for n, e in REGISTRY.items()]
