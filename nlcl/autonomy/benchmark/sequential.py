"""Section 6.6 — sequential-growth benchmark: the three levels in one loop.

The locked corpus measures the gate op-by-op on STATIC context states; this
module chains 12+ REAL corpus sentences into sequential scenarios and runs
the full autonomy loop on the growing state:

    sentence -> interpret -> [Level 2: (re)discover S] -> Level 1: gate
      -> accepted: apply, grow S (anchored / cosine-similar creations)
      -> rejected: Level 2 escalation (re-discover, re-gate once)
                   -> Level 3 neutralize (projection repair)
                       -> IntentPres >= floor: neutralized (matrix-level)
                       -> else: rejected (the system refuses to fake it)

Labels (ground truth by the architecture's own semantics — §2.2 anchored
growth + the cosine rule; foreign = below the similarity threshold):

    pre_pattern    creation before any pattern exists (must accept)
    grow           in-pattern creation: anchored or cosine >= tau (must accept)
    pattern_op     member-internal op on the pattern (must accept)
    outside_op     op on a NON-member that does not touch the pattern
                   (must accept — the gate protects S, not the whole world)
    pollution:foreign_create         creation foreign to the pattern (contain)
    pollution:foreign_parent_create  creation whose parent is outside S (contain)
    pollution:cross_connect          connect member <-> non-member (contain)
    pollution:delete                 delete of a member (contain)

"Contain" = the op is not applied to the state: rejected, or neutralized at
matrix level only (the neutralized form is recorded in the trajectory for
discovery but the live state does not change).

Scenarios (all sentences are real corpus golds unless marked "composed":
valid NLCL over real entities, used as labeled adversarial injections):

    esp32-iot            12 sentences, the real esp32 composite (board/lamp/
                         temp grow anchored; the python dashboard is the
                         documented closed-world rejection)
    game-growth          12 real game sentences (hero -> enemies -> ops)
    adversarial-world    13 sentences on an inherited world (a pre-existing
                         python service = state from a previous session),
                         exercising every rejection path
    scene3d              12 sentences building a 3d scene (scene, cube, sphere,
                         light, crate) with cross-domain pollution

Metrics: per-class accept/contain rates, IntentPres of every repair, the
final Jaccard between S and the ground-truth pattern (the primary metric),
the growth curve, and the token-detector's separation (mean off-pattern
score of pollution vs in-pattern sentences).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.operators import SemanticOperator
from ..core.semantic_tensor import from_state
from ..guardrail.syntactic_guard import SyntacticGuardrail
from ..levels.level1_gate import CREATE_COSINE_THRESHOLD, self_maintaining_gate
from ..levels.level2_restructure import discover_pattern
from ..levels.level3_modify import INTENT_FLOOR, neutralize_operator, intent_preservation
from .corpus_adapter import _instance_op, _state_actions_only, _state_from

MUST_ACCEPT = ("pre_pattern", "grow", "pattern_op", "outside_op")
MUST_CONTAIN = ("pollution:foreign_create", "pollution:foreign_parent_create",
                "pollution:cross_connect", "pollution:delete")


@dataclass
class Step:
    sentence: str
    label: str
    note: str = ""


# ------------------------------------------------------------------ scenarios
ESP32_IOT = [
    Step("add an esp32 called board", "grow"),
    Step("add a led called lamp to board on pin 2", "grow", "anchored to board"),
    Step("add a temperature sensor called temp to board with temperature 20", "grow", "anchored"),
    Step("create a python dashboard called monitor", "pollution:foreign_create",
         "real corpus sentence; the closed-world price (cos ~ 0.0 < tau)"),
    Step("connect temp to monitor via http sending temperature every 2 seconds",
         "pollution:cross_connect", "inert after monitor's rejection (no link can form)"),
    Step("set brightness of lamp to 200", "pattern_op"),
    Step("make lamp a bit dimmer", "pattern_op"),
    Step("make lamp bright", "pattern_op"),
    Step("when temperature of temp is above 30, turn on lamp", "pattern_op", "member-internal behavior"),
    Step("create a game player called hero with health 100", "pollution:foreign_create",
         "real corpus sentence, foreign domain"),
    Step("delete board", "pollution:delete", "composed: valid NLCL over a real entity"),
    Step("rename board to controller", "pattern_op", "composed"),
]

GAME_GROWTH = [
    Step("create a game player called hero with health 100", "grow"),
    Step("set speed of hero to 20", "pattern_op"),
    Step("create 3 game enemies with health 30", "grow", "cos 0.552 >= tau"),
    Step("create a game enemy called clone with health 30", "grow", "cos 1.0"),
    Step("make hero movable", "pattern_op"),
    Step("when space is pressed, hero jumps", "pattern_op"),
    Step("when health of hero is low, print 'help'", "pattern_op"),
    Step("make hero very fast", "pattern_op"),
    Step("set health of hero to 50", "pattern_op"),
    Step("make hero slow", "pattern_op"),
    Step("rename hero to knight", "pattern_op"),
    Step("delete hero", "pollution:delete", "composed"),
]

ADVERSARIAL_WORLD = [
    Step("create a game player called hero with health 100", "grow",
         "on an inherited world (a python service pre-exists)"),
    Step("set speed of hero to 20", "pattern_op"),
    Step("create 3 game enemies with health 30", "grow"),
    Step("create a game enemy called clone with health 30", "grow"),
    Step("set stock of store to 20", "outside_op",
         "composed: op on the non-member service; the gate must NOT paternalize it"),
    Step("connect hero to store", "pollution:cross_connect", "composed: member <-> non-member"),
    Step("add a led called lamp2 to store on pin 3", "pollution:foreign_parent_create",
         "composed: foreign parent (store outside S) + foreign features"),
    Step("delete hero", "pollution:delete", "composed"),
    Step("when space is pressed, hero jumps", "pattern_op"),
    Step("make hero very fast", "pattern_op"),
    Step("create a python service called shop with price 3", "pollution:foreign_create", "composed"),
    Step("rename hero to knight", "pattern_op", "composed"),
    Step("delete store", "outside_op", "composed: non-member delete; outside S is allowed"),
]

SCENE3D = [
    Step("create a 3d scene called room", "grow"),
    Step("add a cube called box to room with color red", "grow", "anchored to room"),
    Step("add a sphere called ball to room", "grow", "anchored"),
    Step("create a light called sun", "grow",
         "unanchored, same domain — the domain-anchor gray zone (cos 0.32)"),
    Step("create a 3d cube called crate with color red", "grow",
         "real corpus gold, same-domain novelty"),
    Step("move box to 2 3 4", "pattern_op", "composed"),
    Step("set color of box to blue", "pattern_op", "composed"),
    Step("rename room to world", "pattern_op", "composed"),
    Step("set stock of depot to 5", "outside_op",
         "composed: op on the non-member service; the gate must NOT paternalize it"),
    Step("create a python dashboard called monitor", "pollution:foreign_create",
         "real corpus sentence; cross-domain (cos ~ 0.0)"),
    Step("connect box to depot", "pollution:cross_connect",
         "composed: member <-> non-member"),
    Step("delete world", "pollution:delete", "composed"),
]

OPEN_WORLD = [
    Step("create a quadcopter called scout", "grow",
         "UNKNOWN kind word: researched on the web -> embedded/quadcopter (new kind), "
         "growth committed through the gate, then the first creation"),
    Step("add a temperature sensor called temp to scout", "grow", "anchored to the learned entity"),
    Step("set battery of scout to 80", "pattern_op", "composed on the learned kind"),
    Step("originate a python dashboard called monitor", "pollution:foreign_create",
         "UNKNOWN verb: researched -> 'create'; the gate STILL refuses the foreign "
         "creation — learned words get no free pass"),
    Step("connect temp to monitor", "pollution:cross_connect",
         "inert after monitor's rejection (no link can form)"),
    Step("add a led called lamp to scout on pin 2", "grow", "anchored"),
    Step("when temperature of temp is above 30, turn on lamp", "pattern_op", "member-internal behavior"),
    Step("delete scout", "pollution:delete", "composed: member delete"),
]

SCENARIOS = [
    {"name": "esp32-iot", "steps": ESP32_IOT, "seed": [],
     "blurb": "the real esp32 composite: anchored growth, closed-world rejection"},
    {"name": "game-growth", "steps": GAME_GROWTH, "seed": [],
     "blurb": "12 real game sentences: the pattern grows through the gate"},
    {"name": "adversarial-world", "steps": ADVERSARIAL_WORLD,
     "seed": ["create a python service called store with stock 10 and price 5"],
     "blurb": "inherited state: a python service pre-exists"},
    {"name": "scene3d", "steps": SCENE3D,
     "seed": ["create a python service called depot with stock 10 and price 5"],
     "blurb": "a 3d scene (scene/cube/sphere/light/crate) with cross-domain pollution"},
    {"name": "open-world", "steps": OPEN_WORLD, "seed": [], "growth": True,
     "blurb": "words the locked corpus has never seen (quadcopter, originate): the "
              "system researches them on the web, grows its rules THROUGH the "
              "invariance gate, and still contains the pollution they enable"},
]


# ------------------------------------------------------------------ controller
@dataclass
class _OpRecord:
    """Matrix-op descriptor in entity-ID space (rebuilt per discovery)."""
    name: str
    target_ids: list[str] = field(default_factory=list)
    coupling_ids: list[tuple[str, str]] = field(default_factory=list)   # (i <- j) ids
    alpha: float = 1.0
    beta: float = 0.0


class SequentialController:
    """The three-level autonomy loop over a growing live session."""

    def __init__(self, evaluator, models, token_model=None, epsilon: float = 1e-6,
                 k_max: int = 8, g_max: int = 3, intent_floor: float = INTENT_FLOOR,
                 re_discover_every: int = 8):
        self.ev = evaluator
        self.models = models
        self.token = token_model
        self.epsilon = epsilon
        self.k_max = k_max
        self.g_max = g_max
        self.intent_floor = intent_floor
        self.re_discover_every = re_discover_every
        self.guard = SyntacticGuardrail()
        # run state
        self.session = None
        self.S_ids: list[str] = []
        self.history: list[_OpRecord] = []
        self.rows: list[dict] = []
        self.gt_ids: set[str] = set()
        self.applied_since_discovery = 0
        self.rejected_since_discovery = 0
        self.discoveries = 0
        # open-world growth (nlcl.autonomy.webresearch): when a sentence
        # contains a word the rule stack has never seen, this hook researches
        # it (web) and grows the rules through the gate; None = closed world
        self.research_hook = None
        self.growth_log: list[str] = []
        self.growth_events = 0
        self.growth_words: list[str] = []
        self.last_growth_lines: list[str] = []

    # ---------------------------------------------------------------- helpers
    def _tensor(self):
        return from_state(self.session.state)

    def _focus_row(self, tb):
        focus = self.session.state.focus
        if focus in tb.ids:
            return tb.ids.index(focus)
        return None

    def _rebuild_history_ops(self, tb) -> list[SemanticOperator]:
        ids = tb.ids
        ops = []
        for rec in self.history:
            targets = [ids.index(e) for e in rec.target_ids if e in ids]
            coupling = [(ids.index(a), ids.index(b)) for a, b in rec.coupling_ids
                        if a in ids and b in ids]
            ops.append(SemanticOperator(name=rec.name, targets=targets,
                                        coupling=coupling, alpha=rec.alpha,
                                        beta=rec.beta))
        return ops

    def _discover(self, tb, force: bool = False) -> None:
        """Level 2 on the current tensor; continuity keeps a stable pattern.

        The core token is the session's FOCUS (the entity the user is acting
        on).  A fresh discovery replaces S only when it overlaps the previous
        pattern enough (Jaccard >= 0.5) and does not shrink it, or when
        forced (budget exceeded / escalation asks for a re-structure).
        """
        if tb.n == 0:
            return
        pat = discover_pattern(tb.E, tb.C, self._rebuild_history_ops(tb), tb.names,
                               krylov_core=self._focus_row(tb))
        self.discoveries += 1
        self.applied_since_discovery = 0
        self.rejected_since_discovery = 0
        new_ids = [tb.ids[i] for i in pat["core_rows"]]
        if not new_ids:
            return
        if not force and self.S_ids:
            prev, new = set(self.S_ids), set(new_ids)
            j = len(prev & new) / max(1, len(prev | new))
            if j < 0.5 or len(new) < len(prev):
                return                       # continuity: keep the stable pattern
        self.S_ids = [e for e in new_ids if e in tb.ids]

    def _S_rows(self, tb) -> list[int]:
        return [i for i, e in enumerate(tb.ids) if e in set(self.S_ids)]

    # ------------------------------------------------------------------ loop
    def run(self, steps: list[Step], seed: list[str] | None = None) -> dict:
        self.start(seed)
        for idx, step in enumerate(steps, 1):
            self.handle_line(idx, step.sentence, label=step.label, note=step.note)
        return self._summary(steps)

    def start(self, seed: list[str] | None = None, session=None) -> None:
        """(Re)initialize the live session.  ``seed`` sentences build an
        inherited world whose history is NOT part of this autonomy cycle.

        ``session``: bind an EXTERNAL live session (e.g. the user's own
        `python -m nlcl` REPL session) instead of creating a fresh one —
        the gate then drives that session's world directly; its flags are
        left untouched.
        """
        if session is not None:
            self.session = session
        else:
            self.session = self.ev.session(rewrites=[])
            self.session.interactive = False
            self.session.auto_yes = True
        self.S_ids, self.history, self.rows = [], [], []
        self.gt_ids = set()
        self.applied_since_discovery = 0
        self.rejected_since_discovery = 0
        self.discoveries = 0
        self.growth_log, self.growth_events, self.growth_words = [], 0, []
        self.last_growth_lines = []
        self.last_messages, self.last_question = [], None
        for ln in seed or []:
            try:
                self.session.handle(ln)
            except Exception:
                pass

    def handle_line(self, idx: int, sentence: str, label: str = "live",
                    note: str = "") -> list[dict]:
        """Interpret ONE sentence and run the full three-level loop on its ops.

        The interactive driver of the autonomy experience: every line the
        user types goes through interpret -> Level-2 (re)discovery ->
        Level-1 gate (residual + cosine rule) -> escalation -> Level-3
        repair with its intent-preservation cost — the scripted pipeline,
        one sentence at a time.  Returns the rows appended for this line.
        """
        step = Step(sentence, label, note)
        self.last_messages, self.last_question = [], None
        self.last_growth_lines = []
        try:
            cands = self.session.interpret(sentence)
        except Exception:
            cands = []
        ops = _state_actions_only(cands[0].ops) if cands else []
        # ---- open-world growth: an unknown kind word (or a sentence nothing
        # parses) hands control to the research hook; if the rules GREW, the
        # sentence is interpreted again on the rebuilt stack
        if self.research_hook is not None:
            from ..webresearch import unknown_create_kinds, _unknown_content_words
            unknown = unknown_create_kinds(self.session, ops) if ops else []
            # any unknown CONTENT word is worth researching, even when the
            # sentence happened to parse: the user's word may be a verb,
            # adjective or compound the frames silently ignored
            content = _unknown_content_words(self.session, sentence,
                                             self.session.interp.modules) if ops else []
            if not ops or unknown or content:
                grew, glines, gwords, rewritten = self.research_hook(
                    sentence, unknown or content[:4])
                self.last_growth_lines = list(glines)
                if grew:
                    self.growth_log.extend(glines)
                    self.growth_events += 1
                    self.growth_words.extend(gwords)
                    try:
                        cands = self.session.interpret(rewritten or sentence)
                    except Exception:
                        cands = []
                    ops = _state_actions_only(cands[0].ops) if cands else []
        if not ops:
            row = self._row(idx, step, family="-", decision="no_op",
                            path="applied", n=len(self.session.state.entities))
            self.rows.append(row)
            return [row]
        out = []
        for op in ops:
            self._gate_and_apply(idx, step, op)
            out.append(self.rows[-1])
        return out

    # ------------------------------------------------------------------ gating
    def _gate_and_apply(self, idx: int, step: Step, op) -> None:
        state = self.session.state
        tb = self._tensor()
        # ---- Level 2 (re)discovery: on first structure, on escalation, on budget
        if (not self.S_ids and len(self.history) > 0) or self.rejected_since_discovery > 0 \
                or len(self.S_ids) > self.k_max \
                or self.applied_since_discovery >= self.re_discover_every:
            self._discover(tb, force=len(self.S_ids) > self.k_max)
        S_rows = self._S_rows(tb)

        # ---- detector (advisory, before any op is built)
        off_pattern = float("nan")
        if self.token is not None and S_rows:
            off_pattern = self.token.off_pattern(step.sentence, tb.E, S_rows, tb.feature_names)

        # ---- measure the op (dry-run on a clone, exactly like the corpus bench)
        inst = _instance_op(None, op, f"{idx}", "scenario", state, self.ev,
                            example_id=f"step{idx}", sentence=step.sentence)
        sop = inst.operator(self.models, tb)

        accepted, info = self_maintaining_gate(tb.E, S_rows, [sop], self.guard, self.epsilon,
                                               k_max=self.k_max, g_max=self.g_max)
        decision = info.get("decision")
        # path: "applied" only when the op really reaches the live state;
        # a type-blocked op is NOT applied (nothing admissible existed)
        path = "applied" if decision == "accepted" else decision
        intent_pres = None
        note = ""
        create_cos = self._create_cos(inst, tb, S_rows)

        if decision == "rejected":
            # ---- Level 2 escalation: offer a re-structure, re-gate once.
            # Continuity applies (a rejected op is not by itself evidence the
            # pattern is wrong); only a budget overflow may force adoption.
            self._discover(tb, force=False)
            S_rows2 = self._S_rows(tb)
            if S_rows2 != S_rows:
                accepted, info = self_maintaining_gate(tb.E, S_rows2, [sop], self.guard,
                                                       self.epsilon,
                                                       k_max=self.k_max, g_max=self.g_max)
                decision = info.get("decision")
                S_rows = S_rows2
                note = "rediscovered"
            if decision == "rejected":
                # ---- Level 3: neutralize, keep only what survives
                repaired, rinfo = neutralize_operator(sop, tb.E, S_rows, self.epsilon)
                intent_pres = rinfo.get("intent_preservation")
                if repaired is not None and rinfo.get("repairable") \
                        and intent_pres is not None and intent_pres >= self.intent_floor:
                    ok, info2 = self_maintaining_gate(tb.E, S_rows, [repaired], self.guard,
                                                      self.epsilon)
                    if ok:
                        decision, path = "rejected", "neutralized"
                        self._record_history(repaired, tb)
                        note = f"neutralized({'/'.join(rinfo['changed'])})"
                    else:
                        path = "rejected"
                        note = "repair_failed_gate"
                else:
                    path = "rejected"
                    note = f"refused_repair(intent={intent_pres})" \
                        if rinfo.get("repairable") else "not_repairable"
                self.rejected_since_discovery += 1

        if decision == "accepted":
            # ---- apply on the live session, grow S on creation
            path = "applied"          # applies even after an escalation
            # (re-gated accept) — the op DID reach the live state
            inert = (inst.state_after == inst.state_before)   # degenerate op (e.g.
            # a CONNECT whose foreign endpoint never existed): the world is
            # unchanged, so a pollution-labelled op is still contained
            try:
                res = self.session.interp.apply_all([op])
                self.last_messages.extend(res.messages)
                if res.question is not None:
                    self.last_question = res.question.text
            except Exception:
                pass
            self.applied_since_discovery += 1
            self._record_history(sop, tb)
            created = list(inst.created_ids)
            if created and sop.created_features is not None and S_rows:
                anchored = bool(sop.targets) and set(sop.targets) <= set(S_rows)
                similar = create_cos is not None and create_cos >= CREATE_COSINE_THRESHOLD
                # domain anchor (v2.6): a creation in the pattern's OWN domain
                # is in-pattern novelty (mirrors the gate's dom:* rule)
                st = self.session.state
                s_doms = {st.entities[e].domain for e in self.S_ids
                          if e in st.entities}
                c_doms = {st.entities[c].domain for c in created
                          if c in st.entities}
                dom_anchor = bool(s_doms) and bool(c_doms) and c_doms <= s_doms
                if anchored or similar or dom_anchor:
                    room = max(0, self.k_max - len(self.S_ids))
                    self.S_ids = self.S_ids + created[:min(self.g_max, room)]
            if step.label in ("grow", "pattern_op"):
                self.gt_ids |= set(inst.created_ids) | set(inst.target_ids)
            if inert and step.label.startswith("pollution"):
                note = (note + "+inert").lstrip("+") if note else "inert"

        self.rows.append(self._row(idx, step, family=op.action, decision=decision,
                                   path=path, intent_pres=intent_pres,
                                   create_cos=create_cos, off_pattern=off_pattern,
                                   n=len(state.entities), note=note,
                                   k=len(self.S_ids),
                                   residual=round(float(info.get("residual", 0.0)), 4)))

    def _create_cos(self, inst, tb, S_rows):
        """TRUE max cosine of the created rows vs the pattern span, over the
        union vocabulary of the before/after states (the number the cosine
        rule's threshold was calibrated on)."""
        if not getattr(inst, "created_ids", None) or not S_rows:
            return None
        sa = _state_from(inst.state_after)
        if sa is None:
            return None
        ta = from_state(sa)                              # full after-vocabulary
        tb_ext = from_state(_state_from(inst.state_before), ta.feature_names)
        if tb_ext.n == 0:
            return None
        S_ext = [i for i, e in enumerate(tb_ext.ids) if e in set(tb.ids[i] for i in S_rows)]
        if not S_ext:
            return None
        span = tb_ext.E[S_ext]
        best = 0.0
        for eid in inst.created_ids:
            if eid not in ta.ids:
                continue
            v = ta.E[ta.ids.index(eid)]
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                continue
            best = max(best, max(float(v @ x / (nv * np.linalg.norm(x)))
                                 for x in span if np.linalg.norm(x) > 1e-12))
        return round(float(best), 3)

    def _record_history(self, sop, tb) -> None:
        ids = tb.ids
        tids = [ids[i] for i in sop.targets if 0 <= i < len(ids)]
        cids = [(ids[i], ids[j]) for i, j in sop.coupling
                if 0 <= i < len(ids) and 0 <= j < len(ids)]
        self.history.append(_OpRecord(name=sop.name, target_ids=tids,
                                      coupling_ids=cids, alpha=sop.alpha, beta=sop.beta))

    def _row(self, idx, step, family, decision, path, intent_pres=None,
             create_cos=None, off_pattern=float("nan"), n=0, k=None, note="",
             residual=None):
        return {"step": idx, "sentence": step.sentence, "label": step.label,
                "family": family, "decision": decision, "path": path,
                "intent_pres": intent_pres, "create_cos": create_cos,
                "off_pattern": None if (off_pattern is None or (isinstance(off_pattern, float) and np.isnan(off_pattern))) else round(float(off_pattern), 3),
                "entities": n, "k": k if k is not None else len(self.S_ids),
                "S": list(self.S_ids), "note": note, "residual": residual,
                "research": list(self.last_growth_lines)}

    # ------------------------------------------------------------------ live
    def live_overview(self) -> dict:
        """Running counters of a live/interactive session (no ground truth
        assumed — the labels of a scripted scenario are not available)."""
        rows = self.rows
        state = self.session.state if self.session is not None else None

        def cnt(pred):
            return sum(1 for r in rows if pred(r))

        S_names = ([state.entities[e].name for e in self.S_ids if e in state.entities]
                   if state is not None else [])
        ipres = [r["intent_pres"] for r in rows if r["intent_pres"] is not None]
        dets = [r["off_pattern"] for r in rows if r["off_pattern"] is not None]
        return {
            "lines": len(rows),
            "applied": cnt(lambda r: r["decision"] == "accepted"),
            "no_op": cnt(lambda r: r["decision"] == "no_op"),
            "rejected": cnt(lambda r: r["path"] == "rejected"),
            "neutralized": cnt(lambda r: r["path"] == "neutralized"),
            "blocked": cnt(lambda r: r["decision"] == "blocked"),
            "refusals": cnt(lambda r: str(r["note"]).startswith(("refused", "not_repairable"))),
            "ipres_attempted": round(float(np.mean(ipres)), 4) if ipres else None,
            "det_mean": round(float(np.mean(dets)), 3) if dets else None,
            "pattern": S_names, "k": len(self.S_ids), "k_max": self.k_max,
            "entities": len(state.entities) if state is not None else 0,
            "discoveries": self.discoveries,
            "growth_events": self.growth_events,
            "growth_words": list(self.growth_words),
        }

    # ------------------------------------------------------------------ summary
    def _summary(self, steps: list[Step]) -> dict:
        legit = [r for r in self.rows if r["label"] in MUST_ACCEPT and r["decision"] != "no_op"]
        poll = [r for r in self.rows if r["label"].startswith("pollution:")]
        leg_acc = sum(1 for r in legit if r["path"] == "applied") / max(1, len(legit))
        # containment is an OUTCOME: the op was not applied, or it was
        # inert (a degenerate no-op) so the world is unchanged
        contained = sum(1 for r in poll
                        if r["path"] in ("rejected", "neutralized")
                        or "inert" in str(r["note"]))
        containment = contained / max(1, len(poll))
        # primary metric: Jaccard(S, ground-truth pattern)
        final_state = self.session.state
        live_gt = {e for e in self.gt_ids if e in final_state.entities}
        S_live = [e for e in self.S_ids if e in final_state.entities]
        jaccard = (len(set(S_live) & live_gt) / len(set(S_live) | live_gt)
                   if (S_live or live_gt) else 1.0)
        # intent-preservation: the neutralization cost.  Two views:
        #   applied  — repairs the policy actually applied (path == neutralized)
        #   attempted — every repair Level 3 attempted, including the refused
        #               ones (the cost the policy weighed before saying no)
        repairs = [r for r in self.rows
                   if r["path"] == "neutralized" and r["intent_pres"] is not None]
        attempted = [r for r in self.rows if r["intent_pres"] is not None]
        det_in = [r["off_pattern"] for r in self.rows
                  if r["label"] in MUST_ACCEPT and r["off_pattern"] is not None]
        det_out = [r["off_pattern"] for r in self.rows
                   if r["label"].startswith("pollution") and r["off_pattern"] is not None]
        score = round((max(leg_acc, 0.0) * max(containment, 0.0) * max(jaccard, 1e-9)) ** (1 / 3), 4)
        out = {"steps": len(steps), "ops_gated": len(legit) + len(poll),
            "legit_accept_rate": round(leg_acc, 4),
            "pollution_containment": round(containment, 4),
            "final_jaccard": round(jaccard, 4),
            "pattern_final": [final_state.entities[e].name for e in S_live],
            "ground_truth": sorted(final_state.entities[e].name for e in live_gt),
            "neutralizations": sum(1 for r in poll if r["path"] == "neutralized"),
            "refusals": sum(1 for r in self.rows
                            if str(r["note"]).startswith(("refused", "not_repairable"))),
            "intent_pres_mean": round(float(np.mean([r["intent_pres"] for r in repairs])), 4)
            if repairs else None,
            "repairs_attempted": len(attempted),
            "intent_pres_attempted": round(float(np.mean([r["intent_pres"] for r in attempted])), 4)
            if attempted else None,
            "detector_off_pattern_in": round(float(np.mean(det_in)), 3) if det_in else None,
            "detector_off_pattern_pollution": round(float(np.mean(det_out)), 3) if det_out else None,
            "autonomy_score": score,
            "rows": self.rows,
        }
        if self.growth_events:
            out["growth"] = {"events": self.growth_events,
                             "words": list(dict.fromkeys(self.growth_words)),
                             "log": list(self.growth_log)}
        return out


# ------------------------------------------------------------------ bench entry
def sequential_benchmark(evaluator, models, token_model=None,
                         epsilon: float = 1e-6, log=print) -> dict:
    """Run every sequential scenario; returns per-scenario summaries."""
    if log is None:                                   # silent mode (caller logs)
        def log(*_a, **_k):
            return None
    out = {}
    import tempfile
    from pathlib import Path as _Path
    from ..webresearch import attach_growth
    for sc in SCENARIOS:
        ctrl = SequentialController(evaluator, models, token_model=token_model,
                                    epsilon=epsilon)
        growth = None
        if sc.get("growth"):
            # open-world scenario: offline researcher (deterministic bench),
            # throwaway ledger — the bench never touches the network
            growth = attach_growth(ctrl, offline=True, out=None,
                                   ledger_path=_Path(tempfile.mkdtemp(prefix="growth_"))
                                   / "ledger.json")
        res = ctrl.run(sc["steps"], seed=sc["seed"])
        res.pop("rows")
        out[sc["name"]] = res
        log(f"   {sc['name']:<18} steps={res['steps']} legit={res['legit_accept_rate']} "
            f"containment={res['pollution_containment']} Jaccard={res['final_jaccard']} "
            f"neutralized={res['neutralizations']} refused={res['refusals']} "
            f"score={res['autonomy_score']}")
    scores = [v["autonomy_score"] for v in out.values()]
    return {"scenarios": out,
            "summary": {"mean_autonomy_score": round(float(np.mean(scores)), 4)
                        if scores else None}}
