"""The Blueprint Agent (v2.4): nlcl's creative, autonomous layer.

The human should not have to decide what to build next — the agent does.
It thinks in blueprints: it looks at the world (state, history, the tool
families that already exist, the approvals and disapprovals it has earned),
formulates its own goal, writes the plan down BEFORE acting, executes the
work through the SAME eight gates and canary as everything else (it has no
bypass power at all), then shows the human exactly what it did and asks
the one question only a human can answer: was this good?

    :agent run                  # it picks the goal itself
    :agent like  [feedback]     # approved — recorded, family reinforced
    :agent dislike [feedback]   # rolled back within the window, family down-scored

The ten architecture limitations, absorbed as design features (honest,
deterministic, offline — no neural net is needed to be creative here):

| # | limitation (v8.0/NIA)        | this build's countermeasure          |
|---|------------------------------|--------------------------------------|
| 1 | neural black box (NG6)      | none: every decision is a written    |
|   |                             | blueprint with a human-readable why  |
| 2 | calibration failure         | transparent confidence from state    |
|   |                             | coverage + history; below floor the  |
|   |                             | agent ASKS instead of acting         |
| 3 | adversarial input           | goals are composed from the LOCKED   |
|   |                             | blueprint table; free text is parsed,|
|   |                             | never executed verbatim              |
| 4 | unseen bias (NG4)           | the approval ledger keeps like /     |
|   |                             | dislike per family; disliked         |
|   |                             | families are down-scored, not hidden |
| 5 | unreliable world model      | no imagination: REAL gates, REAL     |
|   |                             | canary, REAL tool calls — evidence   |
|   |                             | replaces prediction                   |
| 6 | fallible safety critic      | the critic IS the eight gates +      |
|   |                             | governance; the agent cannot bypass  |
| 7 | catastrophic forgetting     | the approval ledger persists on disk |
|   |                             | and is consulted before every run    |
| 8 | cost & energy               | bounded budget: at most N forge      |
|   |                             | steps per run, all accounted         |
| 9 | core trust                  | same signed vault + audit chain, no  |
|   |                             | privileged path                       |
|10 | human approval              | the NINTH gate (G9.human_approval):  |
|   |                             | like / dislike, recorded forever,    |
|   |                             | rolled back on dislike                |
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .forge import BLUEPRINTS, parse_intent

CONFIDENCE_FLOOR = 0.55          # below this the agent asks, it does not act
DEFAULT_BUDGET = 3               # forge steps per run (cost, limitation #8)

# families that help describe / name / pack the entities living in state
TEXTY_FAMILIES = ("word_count", "char_count", "line_count", "word_frequency",
                  "title_case", "slugify", "strip_spaces", "extract_numbers")

# words the human actually used -> families they will probably like.
# Deterministic "listening": the agent reads history, it does not guess.
HISTORY_HINTS = {
    "password": ("password_strength", 0.8, "you talked about passwords"),
    "json": ("json_format", 0.8, "you talked about json"),
    "base64": ("base64_encode", 0.7, "you talked about base64"),
    "md5": ("md5", 0.7, "you talked about md5"),
    "hash": ("sha256", 0.6, "you talked about hashing"),
    "slug": ("slugify", 0.7, "you talked about slugs/urls"),
    "url": ("slugify", 0.5, "you talked about urls"),
    "number": ("extract_numbers", 0.6, "you talked about numbers"),
    "temperature": ("celsius_to_fahrenheit", 0.6,
                     "you talked about temperature"),
    "celsius": ("celsius_to_fahrenheit", 0.6,
                 "you talked about celsius"),
    "palindrome": ("palindrome", 0.8, "you talked about palindromes"),
    "uppercase": ("upper", 0.7, "you talked about uppercase text"),
    "lowercase": ("lower", 0.7, "you talked about lowercase text"),
    "reverse": ("reverse", 0.6, "you talked about reversing text"),
    "whitespace": ("strip_spaces", 0.6, "you talked about whitespace"),
    "frequency": ("word_frequency", 0.7, "you talked about frequency"),
}


# ------------------------------------------------------------------- goals
@dataclass(frozen=True)
class Goal:
    """One candidate the agent may pursue — always with a written reason."""
    kind: str            # blueprint family
    sentence: str        # the forge sentence to execute
    name: str            # tool name the forge will pick
    why: str             # the rationale, shown to the human verbatim
    score: float         # utility, transparent composition
    confidence: float    # normalised score, honest not inflated


# ---------------------------------------------------------------- blueprint
@dataclass(frozen=True)
class Step:
    """One executable step of a blueprint (the plan is written first)."""
    index: int
    action: str           # "forge" | "verify"
    detail: str           # what will happen, in one line


@dataclass(frozen=True)
class Plan:
    """The written-down plan — the 'blueprint thinking' artifact."""
    goal: Goal
    steps: tuple[Step, ...]
    risk: str
    verification: str
    rollback: str
    digest: str          # sha256 of the canonical plan — auditable

    def to_dict(self) -> dict:
        return {"goal": self.goal.__dict__, "steps":
                [s.__dict__ for s in self.steps], "risk": self.risk,
                "verification": self.verification, "rollback": self.rollback,
                "digest": self.digest}


# ------------------------------------------------------------------- steps
@dataclass
class StepResult:
    action: str
    detail: str            # sentence / verify line
    outcome: str = "pending"   # promoted | refused | rejected_at_gates | ... | ok
    kind: str = ""             # blueprint family of this step
    gates: list[str] = field(default_factory=list)
    sample: str = ""
    agent: str = ""
    module_path: str = ""
    rolled_back: bool = False


# ------------------------------------------------------------------ report
@dataclass
class AgentReport:
    report_id: str
    state: str                     # awaiting_approval | liked | disliked |
                                  # rolled_back | asked_user | reported | refused
    goal: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    steps: list[dict] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)   # what I did — shown as is
    verdict: str = ""              # like | dislike ("" while awaiting)
    feedback: str = ""
    rolled_back: list[str] = field(default_factory=list)
    totals: dict = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"report_id": self.report_id, "state": self.state,
                "goal": self.goal, "plan": self.plan, "steps": self.steps,
                "lines": self.lines, "verdict": self.verdict,
                "feedback": self.feedback, "rolled_back": self.rolled_back,
                "totals": self.totals, "at": self.at}


# ------------------------------------------------------------ approval ledger
class ApprovalLedger:
    """Persistent like/dislike memory (limitation #7: no forgetting).

    Stored as plain JSON under <home>/agent/approvals.json so a restart,
    a rollback, or a reincarnation keeps what the human taught the agent.
    """

    def __init__(self, home: Path | None = None):
        self.entries: list[dict] = []
        self.path = (Path(home) / "agent" / "approvals.json") if home else None
        if self.path is not None and self.path.is_file():
            try:
                self.entries = json.loads(self.path.read_text("utf-8"))
            except (ValueError, OSError):
                self.entries = []          # corrupted ledger: start honest

    def family_stats(self, kind: str) -> tuple[int, int]:
        likes = dislikes = 0
        for e in self.entries:
            if e.get("kind") == kind:
                if e.get("verdict") == "like":
                    likes += 1
                elif e.get("verdict") == "dislike":
                    dislikes += 1
        return likes, dislikes

    def record(self, kind: str, verdict: str, feedback: str = "",
               report_id: str = "") -> None:
        self.entries.append({"kind": kind, "verdict": verdict,
                              "feedback": feedback, "report_id": report_id,
                              "at": time.time()})
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.entries, ensure_ascii=False, indent=1),
                "utf-8")

    def summary(self) -> dict:
        fam: dict[str, dict] = {}
        for e in self.entries:
            s = fam.setdefault(e["kind"], {"likes": 0, "dislikes": 0})
            if e["verdict"] == "like":
                s["likes"] += 1
            else:
                s["dislikes"] += 1
        return fam

    def history(self, n: int = 8) -> list[dict]:
        return self.entries[-n:]


# -------------------------------------------------------------------- agent
class BlueprintAgent:
    """Creative autonomy with zero bypass power.  The human is the 9th gate."""

    def __init__(self, forge, *, state=None, live=None, home: Path | None = None,
                 budget: int = DEFAULT_BUDGET, audit_sink=None):
        self.forge = forge
        self.state = state                    # pipeline state (may be None)
        self.live = live                      # LiveEnvironment (may be None)
        self.budget = max(1, int(budget))
        self.audit = audit_sink or (lambda e: None)
        self.ledger = ApprovalLedger(home)
        self.current: AgentReport | None = None
        self.history: list[dict] = []

    # -------------------------------------------------- creative formulation
    def _world_signals(self) -> dict:
        """Read the world honestly: what exists, what the human said."""
        entities = getattr(self.state, "entities", None) or {}
        hist = getattr(self.state, "history", None) or []
        kinds = {e.kind for e in entities.values() if hasattr(e, "kind")}
        names = " ".join(str(getattr(e, "name", "")) for e in entities.values())
        recent = " ".join(hist[-24:]).lower()
        return {"n_entities": len(entities), "n_links":
                len(getattr(self.state, "links", None) or {}),
                "kinds": sorted(kinds), "recent": recent, "names": names}

    def formulate_goals(self, k: int = 5) -> list[Goal]:
        """Deterministic, offline creativity: blueprint space x world signals
        x approval memory, scored transparently (ties: family order)."""
        sig = self._world_signals()
        built = self.forge.built
        built_kinds = {info.get("kind") for info in built.values()}
        taken_names = set(built)
        goals: list[Goal] = []
        for bp in BLUEPRINTS:
            likes, dislikes = self.ledger.family_stats(bp.kind)
            score, reasons = 1.0, []
            if dislikes > likes:
                continue        # the human disliked this family: step away
            if bp.kind not in built_kinds:
                score += 0.6
                reasons.append("a tool family you do not have yet")
            else:
                score -= 0.6
                reasons.append("this family already has a tool here")
            if bp.kind in TEXTY_FAMILIES and sig["n_entities"]:
                score += 0.2 * min(sig["n_entities"], 5) / 5
                reasons.append(f"useful for the {sig['n_entities']} "
                               "entit(ies) in your state")
            for word, (family, bonus, why) in HISTORY_HINTS.items():
                if family == bp.kind and word in sig["recent"]:
                    score += bonus
                    reasons.append(why)
            if likes:
                score += 0.15 * likes
                reasons.append(f"you liked {likes} tool(s) of this family")
            why = "; ".join(dict.fromkeys(reasons)) or \
                "the family is available and unbuilt"
            name = bp.name_hint
            sentence = bp.hint
            if name in taken_names:       # creative variant name, deterministic
                i = 2
                while f"{name}_v{i}" in taken_names:
                    i += 1
                name = f"{name}_v{i}"
                sentence = f"build a tool called {name} " \
                    f"that {bp.hint.split(' that ', 1)[-1]}"
            conf = max(0.05, min(0.95, score / 2.6))
            goals.append(Goal(kind=bp.kind, sentence=sentence, name=name,
                              why=why, score=round(score, 3),
                              confidence=round(conf, 3)))
        goals.sort(key=lambda g: (-g.score, g.kind))
        return goals[:k]

    # ------------------------------------------------- blueprint thinking
    def plan(self, goal: Goal) -> Plan:
        """Write the plan BEFORE acting; the digest makes it tamper-evident."""
        steps = (Step(1, "forge",
                      f"forge '{goal.sentence}' through the 8 gates + canary"),
                 Step(2, "verify",
                      f"call the new tool with its shipped sample input and "
                      f"check the real output"))
        canon = json.dumps(
            {"kind": goal.kind, "sentence": goal.sentence, "name": goal.name,
             "steps": [s.__dict__ for s in steps]}, sort_keys=True)
        return Plan(goal=goal, steps=steps,
                    risk="B — live.tool: same gates, same canary, same registry",
                    verification="static + unit.tests + G1-G4 + LG1-LG4 + "
                                 "governance admission + canary + live sample",
                    rollback="rollback controller within the window; "
                             "the vault file is archived as evidence",
                    digest=hashlib.sha256(canon.encode()).hexdigest()[:16])

    # ---------------------------------------------------- autonomous run
    def run(self, goal: str | None = None, *, window_s: float = 0.3,
            budget: int | None = None) -> AgentReport:
        """Do the work itself, then report and wait for the 9th gate.

        With no argument the agent chooses; a sentence pins the goal
        (still parsed against the locked blueprint table — never executed
        verbatim, limitation #3).  A goal that fails honestly does not end
        the run: the next candidate is tried while budget remains.
        """
        started = time.time()
        spent = 0
        cap = self.budget if budget is None else max(1, int(budget))
        rid = hashlib.sha256(f"{time.time()}|{goal}".encode()).hexdigest()[:8]

        # ---- 1. choose (or accept) the goal
        if goal:
            intent = parse_intent(goal)
            if intent is None:
                rep = AgentReport(rid, "refused")
                rep.lines = [
                    f'agent: "{goal}"',
                    "  refused: the sentence matches no blueprint the agent "
                    "is allowed to build",
                    "  goals come from the locked blueprint table — say "
                    "':agent' to see what I can build"]
                self._finish(rep)
                return rep
            chosen = Goal(kind=intent.blueprint.kind, sentence=intent.sentence,
                          name=intent.name,
                          why="you asked for it directly",
                          score=1.0, confidence=1.0)
        else:
            cands = self.formulate_goals(k=3)
            if not cands or cands[0].confidence < CONFIDENCE_FLOOR:
                rep = AgentReport(rid, "asked_user")
                rep.lines = ["agent: I looked at your state, history and my "
                             "approval memory — nothing scores high enough "
                             "for me to choose for you.",
                             "  (that is the confidence floor: I ask "
                             "instead of act when I don't know)"]
                if cands:
                    for g in cands:
                        rep.lines.append(f"  candidate: {g.sentence}  "
                                         f"[conf {g.confidence}] — {g.why}")
                else:
                    rep.lines.append("  every candidate family is already "
                                     "built or disliked by you; your "
                                     "verdicts are the filter")
                rep.lines.append("  pin one yourself: :agent run build a "
                                 "tool that ...")
                rep.goal = {"candidates": [g.__dict__ for g in cands],
                            "memory": self.ledger.summary()}
                self._finish(rep)
                return rep
            chosen = cands[0]

        # ---- 2. write the blueprint first (never act before the plan exists)
        plan = self.plan(chosen)
        rep = AgentReport(rid, "reported")
        rep.goal = chosen.__dict__
        rep.plan = plan.to_dict()
        rep.lines = [f'agent: goal "{chosen.sentence}"',
                     f"  why:    {chosen.why}",
                     f"  plan:   {len(plan.steps)} steps, {plan.risk}, "
                     f"digest {plan.digest}",
                     f"  verify: {plan.verification}"]

        # ---- 3. execute within budget; a failed goal tries the next one
        promoted: list[tuple[str, str]] = []   # (agent name, kind)
        queue = [chosen] + ([] if goal else
                            [g for g in self.formulate_goals(k=4)[1:]])
        tried: set[str] = set()
        for cand in queue:
            if spent >= cap or cand.kind in tried:
                continue
            tried.add(cand.kind)
            step = StepResult(action="forge", detail=cand.sentence,
                              kind=cand.kind)
            self.audit({"type": "agent_forge", "sentence": cand.sentence,
                        "report_id": rid})
            fr = self.forge.forge(cand.sentence, window_s=window_s)
            step.outcome = fr.outcome
            step.gates = list(fr.gates)
            step.agent = fr.intent.get("agent", "")
            step.module_path = fr.module_path
            step.sample = fr.callable_sample
            spent += 1
            if fr.outcome != "promoted":
                why = fr.intent.get("why", "") or fr.outcome
                step.detail = f"{cand.sentence} — {fr.outcome}: {why}"
                rep.steps.append(step.__dict__)
                rep.lines.append(f"  step {spent}: forge did not promote — "
                                 f"{why[:100]}")
                self.audit({"type": "agent_step_failed",
                            "outcome": fr.outcome, "report_id": rid})
                continue              # the budget gives the next goal a chance
            # promoted: record it, then verify live with the shipped sample
            promoted.append((step.agent, cand.kind))
            step.detail = (f"{cand.sentence} — promoted "
                           f"({len([g for g in fr.gates if 'PASS' in g])}"
                           f"/{len(fr.gates)} gates, canary closed)")
            rep.steps.append(step.__dict__)
            rep.lines.append(f"  step {spent}: forge {step.detail}")
            rep.lines.append(f"          vault: {fr.module_path} "
                             f"(+ {fr.test_path})")
            intent = parse_intent(cand.sentence)
            if intent is not None and step.agent:
                s_in, s_want = intent.blueprint.cases[0]
                try:
                    out = self.forge.call_tool(intent.name, s_in)
                    got = out.get("output") if isinstance(out, dict) else out
                    v = StepResult(action="verify",
                                   detail=f"{intent.tool_name}"
                                          f"({s_in!r}) -> {got!r}",
                                   outcome="ok" if got == s_want
                                   else "mismatch",
                                   sample=f"want {s_want!r}")
                    rep.lines.append(
                        f"  verify: {v.detail}"
                        + ("" if got == s_want else
                           f" (want {s_want!r}) — mismatch, reported honestly"))
                except Exception as e:                      # noqa: BLE001
                    v = StepResult(action="verify", detail=str(e)[:120],
                                   outcome="not_callable")
                    rep.lines.append(f"  verify: tool not callable: {e}")
                rep.steps.append(v.__dict__)
            self.audit({"type": "agent_promoted", "tool": cand.name,
                        "report_id": rid})
            break          # the goal is achieved — the budget is for failures

        # ---- 4. totals + the 9th gate
        rep.totals = {"steps": spent, "budget": cap,
                      "promoted": len(promoted),
                      "seconds": round(time.time() - started, 2)}
        rep.lines.append(f"  spent:  {spent} step(s), {rep.totals['seconds']}s, "
                         f"budget {cap}, promoted {len(promoted)}")
        if promoted:
            rep.state = "awaiting_approval"
            rep.lines.append("  state:  AWAITING YOUR APPROVAL — the ninth "
                             "gate (G9.human_approval)")
            rep.lines.append("          :agent like [why]  |  :agent dislike "
                             "[why]  — dislike rolls the work back")
            self.audit({"type": "agent_awaiting_approval",
                        "report_id": rid, "promoted": len(promoted)})
        else:
            rep.lines.append("  state:  nothing was promoted; no approval "
                             "needed — tell me a goal: :agent run <sentence>")
        self._finish(rep)
        return rep

    # ------------------------------------------------- the ninth gate (G9)
    def approve(self, verdict: str, feedback: str = "",
                report_id: str | None = None) -> dict:
        """like | dislike.  Dislike rolls every promoted step back."""
        verdict = str(verdict).strip().lower()
        if verdict not in ("like", "dislike"):
            return {"ok": False,
                    "error": "verdict must be 'like' or 'dislike'"}
        rep = self.current
        if rep is None:
            return {"ok": False, "error": "no run is awaiting approval"}
        if report_id and report_id != rep.report_id:
            return {"ok": False,
                    "error": f"report {report_id} is not the current one"}
        if rep.state != "awaiting_approval":
            return {"ok": False,
                    "error": f"report {rep.report_id} already "
                             f"'{rep.state}'"}
        rep.verdict, rep.feedback = verdict, feedback[:500]
        kinds = []
        for agent, kind in self._promoted_of(rep):
            kinds.append(kind)
            self.ledger.record(kind, verdict, feedback, rep.report_id)
        if verdict == "like":
            rep.state = "liked"
            rep.lines.append(f'  human:  LIKED'
                             + (f" — {feedback}" if feedback else ""))
            rep.lines.append("  learned: this family is reinforced; I will "
                             "build more like it")
            out = {"ok": True, "state": "liked", "rolled_back": [],
                   "kinds": kinds}
        else:
            rep.state = "disliked"
            rolled: list[str] = []
            notes: list[str] = []
            for agent, kind in self._promoted_of(rep):
                ok, note = self._rollback_one(agent, rep.report_id)
                if ok:
                    rolled.append(agent)
                if note:
                    notes.append(note)
            rep.rolled_back = rolled
            rep.lines.append(f'  human:  DISLIKED'
                             + (f" — {feedback}" if feedback else ""))
            rep.lines.append("  rolled back: " + (", ".join(rolled) if rolled
                                                  else "nothing"))
            for n in notes:
                rep.lines.append("  note:  " + n)
            rep.lines.append("  learned: this family is deprioritised; the "
                             "vault file stays archived as evidence")
            out = {"ok": True, "state": "disliked_rolled_back",
                   "rolled_back": rolled, "kinds": kinds, "notes": notes}
        self.audit({"type": "agent_approved", "verdict": verdict,
                    "report_id": rep.report_id, "rolled_back": out.get(
                        "rolled_back", [])})
        return out

    def _promoted_of(self, rep: AgentReport) -> list[tuple[str, str]]:
        """(agent, kind) for steps that actually promoted."""
        out = []
        for s in rep.steps:
            if s.get("action") == "forge" and s.get("outcome") == "promoted" \
                    and s.get("agent"):
                out.append((s["agent"], s.get("kind", "")))
        return out

    def _rollback_one(self, agent: str, rid: str) -> tuple[bool, str]:
        if self.live is None:
            return False, "no rollback controller attached — the tool stays, " \
                          "your dislike is recorded"
        try:
            ok = self.live.rollback_ctl.rollback(
                agent, f"agent report {rid}: human disliked the work")
            return bool(ok), ""
        except Exception as e:                                  # noqa: BLE001
            return False, f"rollback of {agent} failed: {e}"[:140]

    # -------------------------------------------------------------- status
    def status(self) -> dict:
        cands = self.formulate_goals(k=5)
        return {"current": self.current.to_dict() if self.current else None,
                "verdicts": len(self.ledger.entries),
                "families": self.ledger.summary(),
                "history": self.history[-5:],
                "candidates": [g.__dict__ for g in cands],
                "built": dict(self.forge.built),
                "budget": self.budget}

    def _finish(self, rep: AgentReport) -> None:
        self.current = rep
        self.history.append({"report_id": rep.report_id, "state": rep.state,
                              "goal": rep.goal.get("sentence", ""),
                              "at": rep.at})
        if len(self.history) > 50:
            del self.history[:-50]
