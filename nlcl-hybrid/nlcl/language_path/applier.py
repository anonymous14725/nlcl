"""Op application on SystemState — the language path's execution step.

v5.3's interpreter was module-coupled (a full DomainModule registry); this
lean applier implements the same STATE_ACTIONS semantics directly on
``SystemState`` (CREATE / SET / DELETE / CONNECT / DISCONNECT / QUERY) with
the same user-facing message formats, so the vendored hybrid layer's LAG4
shadow-execution gate works unchanged (``from ..interpreter import Interpreter``
resolves to this module via the shim in ``core/interpreter.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .core.ir import Entity, Link, Op, SystemState, ident, singular


@dataclass
class Outcome:
    messages: list[str] = field(default_factory=list)
    meta: list[Op] = field(default_factory=list)
    question: object | None = None
    followup: str | None = None
    changed: bool = False


def _fmt(props: dict) -> str:
    return " ".join(f"{k}={v!r}" for k, v in props.items() if not str(k).startswith("__"))


class Interpreter:
    """Applies parsed ops to a SystemState, one op at a time."""

    def __init__(self, state: SystemState, modules: dict | None = None):
        self.state = state
        self.modules = modules or {}

    # ------------------------------------------------------------------ main
    def apply_all(self, ops: list[Op]) -> Outcome:
        out = Outcome()
        snap_taken = False
        for i, op in enumerate(ops):
            if op.action in ("SHOW", "BUILD", "RUN", "UNDO", "DEFINE", "HELP", "FIX", "SOLVE", "QUERY"):
                out.meta.append(op)
                continue
            if not snap_taken:
                self.state.snapshot()
                snap_taken = True
            r = self.apply(op)
            out.messages += r.messages
            out.changed |= r.changed
        if snap_taken and not out.changed:
            self.state._undo.pop()
        return out

    def apply(self, op: Op) -> Outcome:
        fn = getattr(self, f"_op_{op.action.lower()}", None)
        if not fn:
            return Outcome([f"(ignored unsupported action {op.action})"])
        try:
            return fn(op)
        except ValueError as e:
            return Outcome([f"error: {e}"])

    # ------------------------------------------------------------------ ops
    def _op_create(self, op: Op) -> Outcome:
        st = self.state
        out = Outcome()
        kind = (op.kind or "object").lower()
        domain = (op.domain or self._infer_domain(op, kind)).lower()
        if domain not in self.modules and self.modules:
            domain = self._fallback_domain(kind)
        group = []
        base0 = ident(singular(op.name or kind)) if op.count > 1 else None
        nxt = 1
        if base0:
            import re as _re
            used = [int(m.group(1)) for x in st.entities.values()
                    for m in [_re.fullmatch(rf"{_re.escape(base0)}(\d+)", x.name)] if m]
            nxt = max(used, default=0) + 1
        for i in range(op.count):
            base = op.name or kind
            if op.count > 1:
                base = f"{base0}{nxt + i}"
            name = st.unique_name(base)
            eid = st.new_id(kind)
            props = {k: v for k, v in (op.props or {}).items() if not str(k).startswith("__")}
            parent = None
            if op.parent:
                pe = st.resolve(op.parent)
                if pe is not None:
                    parent = pe.id
                else:
                    out.messages.append(f"note: parent '{op.parent}' not found; created at top level")
            e = Entity(id=eid, name=name, domain=domain, kind=kind, props=props, parent=parent)
            st.entities[eid] = e
            st.focus = eid
            group.append(eid)
            out.messages.append(f"created {domain} {kind} '{name}'"
                                + (f" in {st.entities[parent].name}" if parent else "")
                                + (f" {_fmt(props)}" if props else ""))
        st.focus_group = group if len(group) > 1 else []
        out.changed = True
        return out

    def _target(self, ref) -> Entity:
        e = self.state.resolve(ref if ref is not None else None)
        if not e:
            if ref:
                raise ValueError(f"I can't find '{ref}'. Known: "
                                 f"{', '.join(x.name for x in self.state.entities.values()) or 'nothing yet'}")
            raise ValueError("there is nothing in focus yet - create something first")
        return e

    def _infer_domain(self, op: Op, kind: str) -> str:
        """Which registered domain module knows this kind / keyword."""
        k = (kind or "").lower()
        if not k or k == "object":
            return "general"
        strong = [name for name, m in self.modules.items() if k in {x.lower() for x in (m.kinds or ())}]
        if strong:
            return strong[0]
        weak = [name for name, m in self.modules.items() if k in {x.lower() for x in (m.keywords or ())}]
        if len(weak) == 1:
            return weak[0]
        return "general"

    def _fallback_domain(self, kind: str) -> str:
        k = (kind or "").lower()
        for name, m in self.modules.items():
            if k in {x.lower() for x in (m.kinds or ())}:
                return name
        return "general"

    def _targets(self, ref) -> list[Entity]:
        st = self.state
        if ref and str(ref).startswith("*"):
            k = str(ref)[1:]
            hits = [e for e in st.entities.values() if e.kind == k]
            if hits:
                return hits
            return [self._target(k)]
        if (ref is None or str(ref).lower() in ("them", "they", "all of them")) and getattr(st, "focus_group", None):
            grp = [st.entities[i] for i in st.focus_group if i in st.entities]
            if grp and st.focus in st.focus_group:
                return grp
        return [self._target(ref)]

    def _op_set(self, op: Op) -> Outcome:
        targets = self._targets(op.target)
        out = Outcome(changed=True)
        for e in targets:
            props = dict(op.props or {})
            new_kind = props.pop("__kind__", None)
            if new_kind and new_kind != e.kind:
                e.kind = new_kind
                out.messages.append(f"{e.name} is now a {new_kind}")
            fuzzy_segs = props.pop("__fuzzy__", None)
            relative_segs = props.pop("__relative__", None)
            for k, v in props.items():
                if str(k).startswith("__"):
                    continue
                e.props[k] = v
            self.state.focus = e.id
            shown = _fmt(props)
            out.messages.append(f"set {e.name}: {shown}" if shown else f"set {e.name}")
            out.messages += self._apply_fuzzy(e, fuzzy_segs, relative_segs)
        if len(targets) > 1:
            self.state.focus = targets[-1].id
        return out

    def _apply_fuzzy(self, entity, fuzzy_segs, relative_segs) -> list[str]:
        """Resolve the parser's vague-adjective segments ('make x fast')
        against the vendored fuzzy KB: 'fast' -> speed=8 with the range noted.
        (v5.3 dropped these segments silently; the hybrid applier executes them.)"""
        msgs: list[str] = []
        try:
            from .core import fuzzy
        except Exception:                                          # noqa: BLE001
            return []
        for seg in (fuzzy_segs or []):
            adj, hedge, prop = (list(seg) + [None, None])[:3] if isinstance(seg, (list, tuple)) else (seg, None, None)
            try:
                r = fuzzy.set_value(entity, str(adj), hedge, prop)
            except Exception as e:                                 # noqa: BLE001
                msgs.append(f"  note: could not resolve '{adj}' ({e})")
                continue
            if r:
                entity.props[r[0]] = r[1]
                msgs.append(f"  {entity.name}: {r[0]} = {r[1]!r}  ({r[2]})")
        for seg in (relative_segs or []):
            word, amount, factor, prop = (list(seg) + [None, None, None, None])[:4] if isinstance(seg, (list, tuple)) \
                else (seg, None, None, None)
            try:
                r = fuzzy.change_value(entity, str(word), amount, factor, prop)
            except Exception as e:                                 # noqa: BLE001
                msgs.append(f"  note: could not resolve '{word}' ({e})")
                continue
            if r:
                entity.props[r[0]] = r[1]
                msgs.append(f"  {entity.name}: {r[0]} = {r[1]!r}  ({r[2]})")
        return msgs

    def _op_delete(self, op: Op) -> Outcome:
        st = self.state
        targets = self._targets(op.target if op.target else None)
        out = Outcome(changed=True)
        for e in targets:
            kids = [k for k, x in st.entities.items() if x.parent == e.id]
            if kids:
                out.messages.append(f"note: '{e.name}' had {len(kids)} children; they moved to top level")
                for k in kids:
                    st.entities[k].parent = None
            st.entities.pop(e.id, None)
            out.messages.append(f"deleted '{e.name}'")
        if st.focus and st.focus not in st.entities:
            st.focus = next(iter(st.entities), None)
        return out

    def _op_connect(self, op: Op) -> Outcome:
        st = self.state
        a = self._target(op.target)
        dst_ref = op.dst or op.parent or op.name
        b = self._target(dst_ref)
        proto = (op.via or "linked").lower()
        eid = st.new_id("link")
        st.links[eid] = Link(id=eid, src=a.id, dst=b.id, via=proto, props={})
        out = Outcome(changed=True)
        out.messages.append(f"connected {a.name} to {b.name} ({proto})")
        return out

    def _op_disconnect(self, op: Op) -> Outcome:
        st = self.state
        a = self._target(op.target)
        dst_ref = op.dst or op.parent or op.name
        b = self._target(dst_ref)
        removed = []
        for lid, l in list(st.links.items()):
            pair = {l.src, l.dst}
            if a.id in pair and b.id in pair:
                st.links.pop(lid)
                removed.append(l)
        out = Outcome(changed=bool(removed))
        if removed:
            out.messages.append(f"disconnected {a.name} from {b.name} ({len(removed)} link(s))")
        else:
            out.messages.append(f"note: no link between {a.name} and {b.name} existed")
        return out

    def _op_query(self, op: Op) -> Outcome:
        """Read-only answer from the live state (never mutates anything)."""
        st = self.state
        e = self._target(op.target)
        props = op.props or {}
        want = props.get("prop", "")
        answers = []
        if want:
            for key in e.props:
                if str(key).lower() == str(want).lower():
                    answers.append(f"{e.name}'s {key} is {e.props[key]!r}")
        if not answers:
            if e.props:
                answers.append(f"{e.name} has: {_fmt(e.props)}")
            else:
                answers.append(f"{e.name} has no properties yet")
        return Outcome(messages=[f"{a}" for a in answers])

    def _op_move(self, op: Op) -> Outcome:
        return Outcome([f"note: MOVE executes in the module runtime (not in this lean applier); nothing changed"])
