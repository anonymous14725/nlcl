# AgenticOS — NLCL Hybrid AgentOS v3.1 (architecture v9.0)

**Version 3.1.0** — the hybrid AgentOS integrating the **NLCL Omni-Device
Autonomous AgentOS (v9.0)** architecture and **Appendix A's five
countermeasures** as seven real layers, running as a standalone program —
and, after the **external security review of v3.0**, rebuilt on honest
foundations (see *What the review found and what changed* below):

```bash
AgenticOS                # the REPL — no `python -m nlcl` anywhere
AgenticOS boot           # POST + login + kernel gate + autonomous cycle
AgenticOS kernel         # the safety kernel's card + policy matrix
AgenticOS device         # synthesize USB drivers (capture -> binary analysis -> HIL)
AgenticOS v9             # run all seven layers end to end
```

Three ways to launch, all the same CLI:

| launcher | how | needs |
|---|---|---|
| **`AgenticOS.bat`** (Windows) / **`./agenticos`** (Unix) / `agenticos.py` | run from the repo root | only Python + `numpy` + `pynacl` |
| **`AgenticOS` console script** | after `pip install .` (maturin) | the installed package |
| **`agenticos(.exe)` native launcher** | after `cargo build -p agenticos --release` (std-only, compiles in seconds) | a Python interpreter with `nlcl` |

`crates/agenticos` is a dependency-free Rust binary: it locates an interpreter
(`NLCL_PY`, then `python3`/`python`, then Windows' `py -3`), verifies the
`nlcl` package imports, and hands its arguments to the same CLI — and it
fails loudly with fix instructions when Python or the package is missing.

## The seven layers of architecture v9.0 (all in this build, all tested)

| Layer | Module | What is real here (and what is NOT claimed) |
|---|---|---|
| **L1 — Safety Kernel** (process-isolated, model-checked) | `nlcl/governance/safety_kernel*.py`, `kernel_ipc.py`, `docs/safety_kernel.tla` | a SEPARATE process answering through one signed IPC path — requests are now SIGNED with a per-session client key, the pipe is channel-bound (a request claiming `kernel`/`user:admin` is refused as impersonation), responses are Ed25519-verified, fail-closed on crash/timeout/bad hash; policy matrix (risk A/B/C), resource limits; the exhaustive check explores **8,000 states against an INDEPENDENT hand-transcribed oracle** (a planted bug in the decision function makes it fail — tested). A TLA+ spec ships; TLC/Kani need external toolchains and are NOT part of this repo's green suite. The Rust mirror (`crates/nlcl-core/src/safety_kernel.rs`) is cross-checked against the same table under `#![forbid(unsafe_code)]`. NOT "formally verified" in the Coq/Kani sense, and "unfireable" was marketing — the parent process owns the pipe; what holds is: generated code cannot forge responses (key lives only in the parent), and the kernel's refusals cannot be bypassed through the sanctioned APIs |
| **L2 — Sparse MoE Brain (research-scale)** | `nlcl/brain/` | a real sparse MoE streaming expert matrices from disk (NVMe tiers) into VRAM/RAM with an online-trained router predictor, tiered LFU+aging cache, double-buffered adaptive prefetch. **~8.4M parameters, NOT trillion-parameter** — it is a working, honest, small-scale demonstration of the A.2 streaming architecture (weights are fixed-seed test matrices, never trained). The reported `prefetch_hit_rate` is PREDICTION quality (routed experts that were in the predicted set: ~0.47 trained, ~0.006 for an adversarial predictor — the causality is tested); p50/p95/p99 come from the A.2 COST MODEL (labeled `accounted_basis: a2-cost-model`) with wall-clock percentiles measured alongside |
| **L3 — Device Body** | `nlcl/device/` | usb-rea toolset (capture/mark/diff/infer/scaffold/replay), 4-stage driver synthesis with Stage-2 binary escalation (a real byte-level static crypto scanner: SHA-256 K-tables, AES S-box, MD5 init; a `SALT=…` config line is EXTRACTED from the vendor binary — the KDF input is never hardcoded on both sides). Ghidra headless is invoked only when actually installed, and its output is trusted only when the headless run completes. State-as-a-File protocol; HIL harness: mock sensors with real HMAC-SHA256 challenge-response admit or quarantine generated drivers, and **generated drivers execute ONLY in a subprocess runner after a static scan** (`nlcl/device/driver_runner.py`) — never imported into the kernel process. `replay_packet` (the one hardware-touching op) asks the Safety Kernel |
| **L4 — Tensor Mind** | `nlcl/tensor_mind/` | 4-tensor attention over (B,P,F,T) state, CP decomposition via real ALS, conflict-free Tensor-Coord with bounded strategic waiting, complexity-aware hierarchical decomposition (randomized-SVD rank, label-propagation clusters ≤ 4 agents), task-specific agent factory |
| **L5 — Simulation & Math** | `nlcl/simmath/` | physics: PyBullet when installed, otherwise a real semi-implicit-Euler integrator (stability-aware substepping); math: SymPy when installed, otherwise a real shunting-yard parser + polynomial expander; results encode as tensors for L4 |
| **L6 — Autonomous Will** | `nlcl/will/` | memory-augmented pip manager (resolve -> Safety-Kernel gate -> sandbox install -> verify import -> admit/rollback; the live env is never touched directly) and the Automated Oversight loop: signed success criteria, trajectory recording, multi-provider ground truth (agreement required), a rule-based teacher, a rectifier bounded to 3 iterations -> quarantine |
| **L7 — Glass Box** | `nlcl/glassbox/`, `nlcl/v9.py` | tensor state viewer, unconscious neural trace (circuit activations per decision), Merkle-rooted hash-linked command log; `AgenticOS glass` or `GET /api/v9` render it; `POST /api/v9/run` runs a layer live from the workbench |

The one scenario of v9.0 §4 — *"connect this USB sensor, understand its
protocol, build the module, simulate its effect"* — is exactly what
`AgenticOS device` + `AgenticOS sim` do (both device modes included:
plaintext framing and encrypted challenge-response), with the audit trail in
the glass box and the HIL harness as the judge.

## What the external review found in v3.0 — and what v3.1 changed

An adversarial review of v3.0 (line-by-line code audit + live probes) found
a systematic gap between claims and reality. Every finding below is fixed,
and each fix carries a regression test:

| # | v3.0 finding | v3.1 fix |
|---|---|---|
| 1 | **The root of trust was a shipped key** — `"42"*32` in every config: anyone with the repo could forge audit leaves and quorum votes | signing keys are NEVER shipped: boot/installer generate a per-install key in `<home>/secrets/` (0600, atomic write); the banned values are refused at boot (BAD_CONFIG); a CI guard fails any build that reintroduces a shipped key |
| 2 | **Requests to the kernel were unsigned; the principal was caller-declared** — a live probe claimed `principal="kernel"` and got identity-class ALLOW; `proc_cmd` was injectable | per-session Ed25519 REQUEST signing (unsigned/forged stdin lines get DENY), the pipe is channel-bound to the agent role (impersonation refused before any policy lookup), `proc_cmd` removed from the public API (tests use the loud `for_tests`), and the kernel binary's self-reported code hash must match the client's copy |
| 3 | **The kernel booted once and was never consulted again** — sandbox, pip, USB, vault never asked it | `nlcl/governance/enforcement.py` wires ONE process-wide gate into dispatcher spawns, pip installs, USB replays and generated-driver execution; a failed kernel boot means fail-closed DENY on every dangerous op, and boot() installs the kernel it started |
| 4 | **Generated drivers were raw-`exec_module`'d in-process** (comment said "sandboxed"; there was none) | static scan (same rulebook as the vault loader, stricter allow-list for drivers) + subprocess runner (`nlcl.device.driver_runner`); the old entry point now raises; the HIL judge reconstructs the device in the child and returns one JSON verdict |
| 5 | **Governance was theatrical** — G2/LG2 inputs hardwired to 0.0, admission defaults utility 0→1, audit leaves written with all-pass, quorum double-voted with one node | unmeasured dimensions REJECT fail-closed ("not admitted: unmeasured…"), the audit leaf carries the REAL per-gate verdicts, the autonomous loop takes live measurements (benchmark, nonsense probe, 5-seed determinism), single-node quorum is ONE honest vote, multi-node quorum without peer transport refuses fail-closed |
| 6 | **Fake metrics** — the token stream was dead input, "hit rate ≥ 0.85" was cache residency (an adversarial predictor passed), p99 came from a cost table | the token drives the routing, hit rate counts predicted-and-routed experts (~0.47 trained; **0.006 adversarial** — causality is asserted in a regression test), accounted latency is labeled `a2-cost-model` with wall-clock percentiles alongside |
| 7 | **Salt circularity** — the mock device and the scaffolded driver both hardcoded `"static-salt"` (the judge and the accused shared notes) | the KDF salt is EXTRACTED from the vendor binary's config line (`SALT=…`); no line, no salt, HIL fails, device is quarantined — honest failure |
| 8 | **Degraded mode was broken** — without PyNaCl the kernel crashed (`NameError: hashlib`) and 21 tests failed; the fallback "public key" doubled as the MAC key | the fallback is fixed and DOCUMENTED as a degraded mode: keyed-MAC over the private pipe, `degraded: true` on the card, and risk-class-A capabilities outside the sandbox are denied fail-closed until PyNaCl is installed; the full suite is green in BOTH planes (CI runs both) |
| 9 | **Dead code + weak tests** — `scan_devices` never wired, one zero-assertion test, a sympy comparison discarded behind `if False`, no CI | `scan_devices` reports the USB inventory in POST; the weak tests assert their claims now; `.github/workflows/ci.yml` runs Python (both crypto planes, 2 OSes), Rust (fmt/clippy/test + `#![forbid(unsafe_code)]` guard) and the shipped-key grep |

---

# NLCL Hybrid AgentOS v2.0 (Brain v6 + UDA + Body + Face + Self)

**Version 2.0.0** — the concrete implementation of *NLCL Autonomous AgentOS v6.0 +
Unified Debug Architecture (UDA)*, extended with the **Glass Box / Embodiment
Architecture** (the Body: tool registry, dispatcher, capability table, sandbox)
and the **Live Self-Modifying Environment** (the Self: code vault, loader,
swap manager, canary router, rollback) plus the OS experience: **hardware
POST, install-time owner account, login-gated boot, and the Persian Glass Box
Workbench**.

> Guiding rule: **Rust owns execution and cryptographic invariants; Python owns policy,
> learning, and diagnosis.** Every Rust↔Python boundary is explicit, signed, and versioned.
> v2.0 adds: **the system may change itself, but never without a witness.**

| Layer | Language | Why |
|---|---|---|
| Kernel hot paths (bus, state store, registry, scheduler) | Rust | deterministic, no GIL |
| Governance (gates G1–G4/LG1–LG4, quorum, audit chain) | Rust | auditable, low-latency |
| Language Safety Path | Python | `_parse_core` (vendored v5.3, byte-for-byte) + gates |
| Evolution Plane (swarm, generator, distillation) | Python | policy and learning |
| UDA debuggers (15) | Python | flexible diagnosis |

## Build & run

```bash
# 1. Rust toolchain (if not present) — https://rustup.rs
# 2. Python side: create + activate a virtualenv first.  The make recipes
#    then self-heal: they install whatever they need (maturin, pytest,
#    pynacl) into the ACTIVE interpreter and call every tool as
#    `python -m ...`, so "make (e=2): maturin not found" cannot happen
#    while the venv is active — even in a brand-new venv.
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 3. Build the Rust core + bindings (module `nlcl_rust`)
make build-rust          # cargo build --release --workspace
make build-py            # pip install maturin (into the venv) + maturin develop --release

# 4. Tests
make test-rust           # 44 tests: bus, store, audit, gates, quorum, tensor,
                         # determinism + the safety-kernel mirror cross-check
make test-py             # 241 passed (+8 env-dependent skips): language path,
                         # boot, kernel, evolution, governance, UDA, e2e,
                         # accounts, hardware, tools, vault, live, workbench,
                         # forge + the v9.0 layers — GREEN IN BOTH CRYPTO
                         # PLANES: with pynacl AND without it (the pure-
                         # Python Ed25519 fallback), which CI runs on 2 OSes

# 5. The OS experience (v2.0)
python -m nlcl install   # create the owner account (username + password, asked at install)
python -m nlcl boot       # POST (reads the real hardware) + LOGIN + autonomous cycle
python -m nlcl web        # the Glass Box Workbench (4-pane, SSE, same login) on :8765

# 6. The classics
python -m nlcl                     # interactive session (profile mid, tools attached)
python -m nlcl self-test           # cross-plane self check
python -m nlcl benchmark           # graded silent-error benchmark
python -m nlcl parse FILE.nl       # parse a file of NL commands
```

Inside the session: `:hw` (real hardware POST), `:tools` (registered body),
`:vault` (the live self), `:forge <sentence>` (build a NEW tool from ONE
English sentence — through the vault, the same 8 gates and the same canary,
then `:call forge.<tool> <text>` runs it in its own OS process),
`:agent` (the Blueprint Agent — it picks the goal itself, `:agent run`, then
`:agent like|dislike [why]` answers the ninth gate),
`:think lidar`, `:evolve-live`, `:debug list`, `:quit`.

Note (v2.1): the Makefile uses `>` as the recipe prefix (`.RECIPEPREFIX`),
so it can never break from TAB/space confusion on Windows.

**Example — the system builds its own tool, end to end:**

```
> :forge build a tool called shouter that shouts text in uppercase now
  intent: shouter [upper]
  vault:   tools/shouter_v1.py (+ tools/test_shouter_v1.py)
  gate:    static / unit.tests / G1..G4 / LG1..LG4 / shadow.exec — all PASS
  governance: admitted (risk B, token ...)
  canary:  {proposal: ..., weight: 0.05, window_s: 0.3}
  outcome: promoted
  body:    forge.shouter registered (capability tool.forge.shouter)
  sample:  forge.shouter('abc') -> 'ABC'
> :call forge.shouter hello world
  {"tool": "shouter", "output": "HELLO WORLD"}
```

**No Rust toolchain?** The system still runs: `nlcl/kernel/_rust.py` falls back to the
pure-Python plane (`nlcl/_py_fallback`) with the same class APIs, REAL Ed25519
(PyNaCl when installed; a self-tested pure-Python implementation verified against
the RFC 8032 vector otherwise — no third-party dependency needed), and the same
fail-closed rules. `python -c "from nlcl.kernel._rust import backend; print(backend())"`
tells you which backend is active.

## v2.4 — the Blueprint Agent: creative autonomy, human approval (G9)

The human does not decide what to build next — **the agent does**.  It looks at
the world (state, the sentences you typed, the tool families that exist, the
like/dislike memory it has earned), writes its plan down FIRST as a signed
blueprint, executes through the SAME 8 gates and canary (zero bypass power),
verifies the new tool live, shows you exactly what it did, and then waits for
the one answer only a human can give:

```
> :agent run
  agent: goal "build a tool that decodes base64 text"
    why:    a tool family you do not have yet
    plan:   2 steps, B — live.tool: same gates, same canary, same registry, digest d18fb2798d01101c
    verify: static + unit.tests + G1-G4 + LG1-LG4 + governance admission + canary + live sample
    step 1: forge build a tool that decodes base64 text — promoted (11/11 gates, canary closed)
            vault: tools/base64_decoder_v1.py (+ tools/test_base64_decoder_v1.py)
    verify: forge.base64_decoder('aGVsbG8=') -> 'hello'
    spent:  1 step(s), 0.58s, budget 3, promoted 1
    state:  AWAITING YOUR APPROVAL — the ninth gate (G9.human_approval)
  > :agent dislike I already have one
    human:  DISLIKED — I already have one
    rolled back: tool.base64_decoder
    learned: this family is deprioritised; the vault file stays archived as evidence
```

`like` records the preference and reinforces that family in future goals;
`dislike` rolls every promoted step back through the real rollback controller
(the vault file is archived as evidence, never deleted) and the family is
stepped away from.  The like/dislike memory persists on disk
(`<home>/agent/approvals.json`) across restarts — it is not RAM.

On the workbench (`python -m nlcl web`): pane ③ carries the agent panel —
one button ("بگذار خودش کار کند"), the live report with every gate line, and
the like/dislike buttons with a feedback field.  Endpoints: `GET /api/agent/status`,
`POST /api/agent/run`, `POST /api/agent/approve` (login-gated like every mutation).

**The ten architecture limitations, absorbed as design features** (the honest,
deterministic, offline version — no neural net is needed to be creative here):

| # | limitation (v8.0/NIA) | this build's countermeasure |
|---|---|---|
| 1 | neural black box | none: every decision is a written blueprint + reason |
| 2 | calibration failure | transparent confidence; below the floor it ASKS (`:agent run` shows candidates instead of acting) |
| 3 | adversarial input | goals come from the LOCKED blueprint table; free text is parsed, never executed |
| 4 | unseen bias | like/dislike per family in the persistent ledger; disliked families are down-scored, not hidden |
| 5 | unreliable world model | no imagination: REAL gates + canary + a live tool call — evidence replaces prediction |
| 6 | fallible safety critic | the critic IS the eight gates + governance; the agent cannot bypass them |
| 7 | catastrophic forgetting | the approval ledger persists on disk and is consulted before every run |
| 8 | cost & energy | bounded budget: at most N forge steps per run, all accounted in the report |
| 9 | core trust | the same signed vault + audit chain; no privileged path |
| 10 | human approval | the NINTH gate (G9.human_approval): like / dislike, recorded forever, rolled back on dislike |

v2.4 also fixes the Windows 2.2 bug structurally: the unit gate now probes
pytest with `find_spec` in the active interpreter BEFORE running it (never by
parsing an OS-specific error message), so a fresh venv without pytest goes
straight to the dependency-free built-in runner — verified end to end in a
pytest-less venv (`scripts/verify_no_pytest_venv.py`): the agent promotes,
the unit gate reads `minitest: 4 passed (built-in runner)`, dislike rolls back.

## Repository layout

```
nlcl-hybrid/
├── Cargo.toml / crates/nlcl-core       # Rust core: bus, state store, audit chain,
│                                       # gate service, quorum (PBFT+Raft), scheduler,
│                                       # registry, tensor buffer, determinism, debug bus
├── crates/nlcl-bindings                # PyO3 module `nlcl_rust`
├── nlcl/                               # Python package
│   ├── boot/                           # bootloader, config, audit replay, recovery
│   ├── kernel/                         # lifecycle, health, security, observability, _rust
│   ├── language_path/                  # vendored v5.3 engine + facades + pipeline
│   ├── evolution/                      # goals, swarm, sandbox, skills, distillation, loop
│   ├── governance/                     # gates wiring, risk, verifier, BRB, meta-testing
│   ├── cross_cutting/                  # 19 policy modules
│   ├── debug/                          # UDA: trace bus, orchestrator, 15 debuggers
│   ├── _py_fallback/                   # pure-Python mirror of nlcl_rust
│   └── shared/                         # models, constants
├── tests/python/                       # 7 test files per the blueprint §9.2
├── tests/rust/                         # see crates/nlcl-core/tests (cargo layout)
└── docs/                               # the implementation blueprint + architecture doc
```

## The sentence pipeline (Language Safety Path)

```
sentence → semantic gate (classify / rule core / rescue / finalize — v5.3)
        → Confidence Gate ─ RULE_CONFIDENT → weights → execute
              │ doubt (no ops / errors / unknown words / low weight)
              ▼ LLM_REQUIRED
        → LLM translator (schema + vocabulary lock, temp 0, seed 42)
        → LAG1 determinism → validation + ONE repair → LAG2
        → LAG3 semantic safety → LAG4 shadow execution → execute
        → distillation proposal → D1/D2/D3 → learned offline rule
```

Every refusal lands in `failures.jsonl`; `python -m nlcl train` replays them as
must-not-execute guards. The graded held-out benchmark measures the silent
error rate (see `python -m nlcl benchmark`).

## v2.0 — the Body, the Self, and the OS experience

```
NLCL v2.0 boot
  POST       → the real machine is read (CPU, RAM, disks, NICs, OS, toolchains)
  INSTALL    → python -m nlcl install asks the owner's username + password
               (PBKDF2-HMAC-SHA256 verifier, lockout after 5 fails — never stored)
  LOGIN      → every boot and every workbench session requires the account
  BODY       → tool registry registers ONLY what can run (environment-aware);
               RUN/BUILD/FIX in the language dispatch REAL tools, sandboxed
               and capability-gated, audited on the signed chain
  SELF       → the Code Vault (~/.nlcl/evolved) is the only writable code path;
               watcher → loader (static + unit + G1–G4 + LG1–LG4 + shadow
               exec on a state clone) → swap manager → 5% canary → promote or
               automatic rollback; agents run in isolated OS processes.
               Unit gates are self-healing: if the active interpreter has no
               pytest, the shipped tests still run under the built-in
               runner (`python -m nlcl.live.minitest`) — a fresh venv can
               never fail a gate for an environmental reason
  FACE       → python -m nlcl web — four-pane Persian workbench (conversation,
               live trace via SSE, vault/code, state) with login and the
               human's Promote/Rollback buttons — plus the forge panel:
               one English sentence in the browser, the same 8 gates +
               canary, then call your tool from the page (POST /api/forge,
               /api/forge/call, GET /api/forge/blueprints)
```

`"run it"` is real now: after `create an object game`, the dispatcher resolves
RUN → `domain.run`, generates real Unity/Godot/HTML5 artefacts under
`.nlcl/build/game` and simulates them. A missing toolchain produces a
structured, honest refusal with a suggestion — never a silent failure.

See `docs/BOOTABLE.md` for the bootable-ISO path (busybox+Python live image
that boots straight into `nlcl boot`), and the honest limitations below.

## Honest limitations (from the blueprint §10, kept true here)

1. PBFT is vote-collection + threshold, not the full 3-phase protocol.
2. The Generator Brain ships with the deterministic offline generator; LLM
   backends are attachable (groq/gemini/openrouter/ollama via the vendored
   v5.3 llm module).
3. Multi-modal tensors: the shape is ready, encoders are not implemented.
4. The RT scheduler is the RM admission test only.
5. TLA+ verification is a Python bridge; models are deployment-specific.
6. The tensor bridge copies; zero-copy DLPack is an optimization for later.

Additionally (documented deviations from the blueprint, all fixes of latent
issues): the blueprint's `Cargo.toml` had a duplicate `blake3` key and missing
`chrono`/`base64` deps; `dlpack.rs` imported pyo3 inside nlcl-core (it lives in
the bindings crate now); the audit chain persists each leaf's Ed25519
signature (the blueprint signed but discarded it, which cannot be re-verified);
the tensor transition's spectral projection uses power iteration (the
blueprint's ndarray SVD would need LAPACK).

## v2.0 honest limitations (kept in the same spirit)

1. **Agents run as isolated OS processes, not subinterpreters.** The LSME
doc prefers Python 3.12+ subinterpreters; the package supports 3.10+ on every
OS, so the honest portable isolation is process-per-agent (same protocol,
same lifecycle, same crash isolation).
2. **The sandbox is subprocess-level by default.** Container isolation only
activates when docker/podman is present and the policy demands it; OS-level
network allowlist enforcement inside the subprocess sandbox is policy-checked
in code, not kernel-enforced.
3. **"Bootable" is a live-ISO path, not a from-scratch kernel.**
`scripts/build_bootable_iso.sh` builds a busybox+Python image that boots into
`nlcl boot` on real hardware (see `docs/BOOTABLE.md`); the OS experience
(POST + install + login + REPL) is the same everywhere.
4. **The workbench is single-writer per session** (LSME limitation 7, kept).
5. **The Rust core is not hot-swapped** (LSME limitation 2, kept): evolved code
is Python in the vault; Rust changes go through the full release process.
6. **Generated code can still be wrong.** The eight gates + canary + rollback
reduce the risk; they do not eliminate it (LSME limitation 4, kept).
