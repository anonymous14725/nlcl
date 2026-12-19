"""The Vocabulary Lock (v5.3, invariant I11): the LLM may only speak NLCL.

The LLM intent translator receives the *live* registry — the entity kinds of
the nine (plus refreshed/synthesized) domains, the IR operation set, and the
property names known to the state, modules and the common vocabulary — and its
output is checked against exactly that snapshot.  Anything else is a schema
violation: it triggers the (single) repair attempt, and after that a refusal
with a structured reason.

The lock is rebuilt per sentence (the state changes between sentences), is
read-only, and never invents vocabulary: unknown kinds are refused with the
`domains refresh <word>` hint, unknown properties with the `:teach` hint.
"""
from __future__ import annotations

from ..ir import ACTIONS, PROTOCOLS, SystemState

# meta ops are open-ended by design (SOLVE text, FIX text, SHOW what) - they
# carry no vocabulary of their own; the interpreter answers them.
OPEN_ACTIONS = {"SHOW", "BUILD", "RUN", "UNDO", "DEFINE", "HELP", "FIX", "SOLVE", "SHELL"}


class VocabularyLock:
    def __init__(self, modules: dict, state: SystemState):
        self.modules = modules
        self.state = state
        self.known_kinds: set[str] = set()
        self.kind_domains: dict[str, str] = {}
        for mname, m in modules.items():
            for k in (m.kinds or {}):
                self.known_kinds.add(str(k).lower())
                self.kind_domains.setdefault(str(k).lower(), mname)
        self.known_domains: set[str] = {str(n).lower() for n in modules}
        self.props: set[str] = set()
        try:
            from ..weights import known_props
            self.props |= set(known_props())
        except Exception:
            pass
        for m in modules.values():
            self.props |= {str(p) for p in (getattr(m, "suggested_props", ()) or ())}
        for e in (state.entities or {}).values():
            self.props |= {str(p) for p in (e.props or {})}

    # ------------------------------------------------------------------ views
    def allowed_kinds(self) -> list[str]:
        return sorted(self.known_kinds)

    def allowed_domains(self) -> list[str]:
        return sorted(self.known_domains)

    def allowed_operations(self) -> list[str]:
        return sorted(ACTIONS)

    def allowed_properties(self) -> list[str]:
        return sorted(self.props)

    def allowed_protocols(self) -> list[str]:
        return sorted(PROTOCOLS)

    # ------------------------------------------------------------------ checks
    def _entity_names(self) -> set[str]:
        names: set[str] = set()
        for e in (self.state.entities or {}).values():
            names.add(e.name.lower())
            names.add(e.kind.lower())
            names.add(e.id.lower())
        return names

    def check_ops(self, ops: list) -> list[dict]:
        """Vocabulary violations of a candidate IR (list of {step,error} dicts)."""
        v: list[dict] = []
        names = self._entity_names()
        created: set[str] = set()
        for op in ops:
            a = op.action
            kind = (op.kind or "").lower() if op.kind else None
            if kind:
                created.add(kind)
            created.add((op.name or "").lower()) if op.name else None
            if a == "CREATE":
                if op.domain and str(op.domain).lower() not in self.known_domains:
                    v.append({"step": "vocabulary_lock", "error": f"unknown domain '{op.domain}'"})
                elif kind and kind not in self.known_kinds:
                    v.append({"step": "vocabulary_lock",
                              "error": f"unknown kind '{kind}' (live registry has "
                                       f"{len(self.known_kinds)} kinds; admit it first: "
                                       f"domains refresh {kind})"})
                elif kind and op.domain:
                    mod = self.modules.get(str(op.domain).lower())
                    dom_kinds = {str(k).lower() for k in ((mod.kinds if mod else {}) or {})}
                    if kind not in dom_kinds:
                        v.append({"step": "vocabulary_lock",
                                  "error": f"kind '{kind}' is not a kind of domain "
                                           f"'{op.domain}' (it belongs to "
                                           f"'{self.kind_domains.get(kind, '?')}')"})
                for p in (op.props or {}):
                    if str(p).startswith("__") or str(p) in ("name", "type", "subtype"):
                        continue
                    if str(p) not in self.props:
                        v.append({"step": "vocabulary_lock",
                                  "error": f"unknown property '{p}' for a new {kind or 'entity'} "
                                           f"(teach it: :teach {p} SET)"})
            elif a in ("SET", "UNSET"):
                tgt = (op.target or "").lower()
                if tgt and tgt not in names and tgt not in created and tgt not in ("it", "this", "that"):
                    v.append({"step": "reference_resolution", "error": f"'{op.target}' is not an existing entity"})
                for p in (op.props or {}):
                    if str(p).startswith("__"):
                        continue
                    ent_props = self._props_of(op.target)
                    if str(p) not in self.props and str(p) not in ent_props:
                        v.append({"step": "vocabulary_lock",
                                  "error": f"unknown property '{p}' on '{op.target or 'it'}' "
                                           f"(teach it: :teach {p} SET)"})
            elif a == "DELETE":
                tgt = (op.target or "").lower()
                if tgt and tgt not in names and tgt not in created:
                    v.append({"step": "reference_resolution",
                              "error": f"cannot delete '{op.target}': no such entity"})
            elif a in ("CONNECT", "DISCONNECT"):
                if a == "CONNECT" and op.via and str(op.via).lower() not in PROTOCOLS:
                    v.append({"step": "vocabulary_lock", "error": f"unknown protocol '{op.via}'"})
                for ref in (op.target, op.dst):
                    r = (ref or "").lower()
                    if ref and r not in names and r not in created and r not in self.known_kinds:
                        v.append({"step": "reference_resolution", "error": f"'{ref}' is not an existing entity"})
            elif a == "RENAME":
                tgt = (op.target or "").lower()
                if tgt and tgt not in names and tgt not in created:
                    v.append({"step": "reference_resolution", "error": f"'{op.target}' is not an existing entity"})
            elif a == "BEHAVIOR":
                tgt = (op.target or "").lower()
                if tgt and tgt not in names and tgt not in created and tgt not in ("it", "this", "that"):
                    v.append({"step": "reference_resolution", "error": f"'{op.target}' is not an existing entity"})
                b = op.behavior or {}
                if not b.get("on") or not b.get("do"):
                    v.append({"step": "operation_validation", "error": "a behaviour needs 'on' and 'do'"})
            elif a == "QUERY":
                tgt = (op.target or "").lower()
                if tgt and tgt not in names and tgt not in created:
                    v.append({"step": "reference_resolution", "error": f"'{op.target}' is not an existing entity"})
                prop = (op.props or {}).get("prop")
                if prop and str(prop) not in self._props_of(op.target) and str(prop) not in self.props:
                    v.append({"step": "vocabulary_lock", "error": f"unknown property '{prop}' on '{op.target}'"})
            elif a == "DOMAIN":
                if op.domain and str(op.domain).lower() not in self.known_domains:
                    v.append({"step": "vocabulary_lock", "error": f"unknown domain '{op.domain}'"})
            elif a in OPEN_ACTIONS:
                continue                      # meta ops carry free text; the runtime answers them
            else:
                v.append({"step": "vocabulary_lock", "error": f"operation '{a}' is not in the IR grammar"})
            names |= created
        return v

    def _props_of(self, target) -> set[str]:
        t = str(target or "").lower().strip()
        if not t or t in ("it", "this", "that"):
            f = self.state.focus
            if f and f in self.state.entities:
                return set(self.state.entities[f].props or {})
            return set()
        for e in (self.state.entities or {}).values():
            if t in (e.name.lower(), e.id.lower(), e.kind.lower()):
                return set(e.props or {})
        return set()

    def brief(self, max_kinds: int = 90, max_props: int = 160) -> str:
        """The lock as prompt text (truncated, deterministic order)."""
        ks = ", ".join(self.allowed_kinds()[:max_kinds])
        ps = ", ".join(self.allowed_properties()[:max_props])
        return (f"ALLOWED KINDS ({len(self.known_kinds)}): {ks}"
                + (f" ... (+{len(self.known_kinds) - max_kinds} more)" if len(self.known_kinds) > max_kinds else "")
                + f"\nALLOWED DOMAINS: {', '.join(self.allowed_domains())}"
                + f"\nALLOWED OPERATIONS: {', '.join(self.allowed_operations())}"
                + f"\nALLOWED PROPERTIES ({len(self.props)}): {ps}"
                + (f" ... (+{len(self.props) - max_props} more)" if len(self.props) > max_props else "")
                + f"\nALLOWED PROTOCOLS: {', '.join(self.allowed_protocols())}")
