# AgenticOS v3.0 — the v9.0 architecture + Appendix A, implemented

This document maps every element of *NLCL Omni-Device Autonomous AgentOS
(v9.0)* and *Appendix A — Limitation Countermeasures* to the exact module,
class and test that implements it in this repository. It is the trace the
auditor follows: every claim in the architecture has a file and a test.

## 1. The four pillars (v9.0 §2) -> where they live

| Principle | Implementation |
|---|---|
| Total Autonomy | the autonomous cycle (`nlcl/evolution/autonomous_loop.py`) + the v9 facade demos (`nlcl/v9.py`); Risk Class C (identity) still requires a human — enforced inside the kernel's policy matrix (`nlcl/governance/safety_kernel_logic.py::RISK_POLICY`) |
| Tensor-Native Thinking | `nlcl/tensor_mind/` (4-tensor attention, CP/ALS, joint plan tensors) and `nlcl/simmath/tensor_encode.py` |
| Visible Unconscious | `nlcl/glassbox/` (NeuralTrace = circuit tracing, TensorStateViewer, CommandLog) rendered by `:glass`, `AgenticOS glass`, `GET /api/v9` |
| Self-Managing Body | `nlcl/will/pip_manager.py` (autonomous, sandboxed installs) + `nlcl/device/driver_synthesis.py` (writes its own drivers) + the v2.x vault/forge/agent planes |
| Fail-Closed Safety | `nlcl/governance/safety_kernel.py` + `safety_kernel_proc.py` (separate process, signed IPC, halt-on-fault) |

## 2. The seven layers (v9.0 §3)

| Layer | v9.0 text | Code |
|---|---|---|
| 1 — Safety Kernel (process-isolated, model-checked) | capability security, fail-closed, channel-bound signed IPC | `governance/safety_kernel_logic.py` (pure decision fn + exhaustive model check against an INDEPENDENT oracle: 8,000 states), `governance/kernel_ipc.py` (role resolution, channel binding, request canonicalisation), `governance/safety_kernel_proc.py` (the process: request signatures, impersonation refusal, degraded-mode policy), `governance/safety_kernel.py` (the client: session binding, code-hash check), `governance/enforcement.py` (the process-wide gate wired into sandbox/pip/USB/driver execution), `docs/safety_kernel.tla` (self-contained spec; TLC/Kani need external toolchains — not part of this repo's green suite), `crates/nlcl-core/src/safety_kernel.rs` (the Rust mirror, `#![forbid(unsafe_code)]`, cross-checked in tests) |
| 2 — Trillion-Parameter Brain | sparse MoE, NVMe streaming, local LLM, semantic memory | `brain/moe_streamer.py` (router -> predictor -> prefetch -> GEMM), `brain/router_predictor.py` (online per-layer heads, adaptive depth), `brain/tiered_cache.py` (VRAM/RAM/NVMe-hot/NVMe-cold, LFU+aging, pinned hot set, tenant isolation), `brain/prefetch_controller.py` (double buffering, latency metrics), `brain/semantic_memory.py` (vector store) |
| 3 — Device Body | usb-rea MCP, driver synthesis, State-as-a-File, HIL | `device/usb_rea.py` (capture_start/stop, mark_action, diff_actions, infer, scaffold_driver, replay_packet), `device/binary_analysis.py` (Stage 2), `device/driver_synthesis.py` (4 stages + repair loop + quarantine), `device/state_file.py`, `device/hil.py` |
| 4 — Tensor Mind | 4-tensor attention, Tensor-Coord, agent factory | `tensor_mind/four_tensor.py`, `tensor_mind/tensor_coord.py` (CP-ALS, refinement, strategic waiting), `tensor_mind/hierarchical.py` (measure/decide/decompose/refine/merge), `tensor_mind/agent_factory.py` |
| 5 — Simulation & Math | PyBullet/MuJoCo, SymPy | `simmath/physics.py` (bridges + built-in integrator with stability-aware substepping), `simmath/symbolic.py` (SymPy bridge + real shunting-yard/polynomial fallback), `simmath/tensor_encode.py` |
| 6 — Autonomous Will | pip manager, module generator, self-testing loop | `will/pip_manager.py` (MEMRES-style resolver, sandbox verify, admit/rollback), `will/oversight.py` (success criteria registry, trajectory recorder, ground-truth providers, teacher, bounded rectifier) — plus the v2.x forge/agent (module generation through the 8 gates) |
| 7 — Glass Box | tensor viewer, unconscious trace, command log | `glassbox/__init__.py`; wired into the workbench via `nlcl/boot/web_boot.py` (`GET /api/v9`, `POST /api/v9/run`) and the REPL (`:glass`) |

## 3. The five countermeasures (Appendix A) -> acceptance tests

### A.2 — Countermeasure 1: predictive prefetching
Components: Router Predictor (A.2.4), Prefetch Controller (double
buffering, adaptive depth), Tiered Expert Cache (15%/35%/35%/15%).
* `nlcl/brain/router_predictor.py`, `prefetch_controller.py`, `tiered_cache.py`
* Acceptance (tests/python/test_brain_v9.py):
  `test_prefetch_hit_rate` (>= 0.85), `test_latency_p99` (<= 2x the
  resident baseline), `test_cache_eviction_never_pins_out`,
  `test_predictor_accuracy_over_10k_events` (>= 0.80 top-1 over 10,500
  routing decisions), `test_tenant_isolation`, `test_predictor_under_10mb`,
  `test_adaptive_depth`.

### A.3 — Countermeasure 2: REA + binary escalation
Stages: capture -> (encrypted?) binary analysis (Ghidra headless when
installed; static crypto scanner always) -> synthesis -> HIL validation
(repair <= 5, then quarantine; key material redacted).
* `nlcl/device/binary_analysis.py`, `driver_synthesis.py`
* Acceptance (tests/python/test_device_v9.py): `test_plaintext_protocol`
  (Stage 2 never invoked), `test_encrypted_protocol` (crypto identified:
  SHA-256 family + `SHA-256(device_serial || static_salt)`), 
  `test_hil_validation`, `test_quarantine_without_binary`,
  `test_key_redaction`, `test_binary_never_executed`,
  `test_replay_requires_confirmation`, `test_state_file_roundtrip_and_staleness`.

### A.4 — Countermeasure 3: hierarchical decomposition
Steps: MEASURE (randomized-SVD CP rank -> CC = R*/agents) -> DECIDE
(<0.35 direct / <0.60 waiting / else decompose) -> DECOMPOSE
(label propagation, clusters <= 4) -> REFINE -> MERGE (bounded
cross-cluster repair; conflicts re-run the high level).
* `nlcl/tensor_mind/hierarchical.py`
* Acceptance (tests/python/test_tensor_mind_v9.py):
  `test_complexity_estimator` (within 10% of the exact 90%-energy rank),
  `test_decomposition_correctness` (partition, no overlap, <= 4/cluster),
  `test_cluster_convergence_and_merge_no_conflicts` (<= 6 iterations,
  zero final conflicts), `test_strategic_waiting_bound` (<= 3 s),
  `test_cp_als_exact_rank`, `test_direct_path_small_problems`.

### A.5 — Countermeasure 4: automated oversight
Steps: outcome verification -> step-level trajectory alignment (first
diverging step) -> root-cause diagnosis (teacher) -> bounded
rectification (<= 3, then quarantine). Criteria signed at task start;
ground truth requires provider agreement.
* `nlcl/will/oversight.py`
* Acceptance (tests/python/test_will_v9.py): `test_outcome_verification`,
  `test_step_alignment`, `test_root_cause_diagnosis`,
  `test_rectification`, `test_bounded_iterations`,
  `test_criteria_tampering_detected`, `test_multi_provider_disagreement`,
  and the pip manager tests (`resolved`/`admitted`/`rolled-back`/memory).

### A.6 — Countermeasure 5: the process-isolated safety kernel
Separate process, structurally unique path, signed REQUESTS and
ALLOW/DENY responses (the pipe is channel-bound: claiming kernel/
user:admin over it is refused as impersonation), fail-closed at two
levels, exhaustive model check against an independent oracle (8,000
states; a planted decision-logic bug fails it — tested), boot refusal
when the kernel cannot start or its code hash mismatches, and a
DOCUMENTED degraded keyed-MAC mode when PyNaCl is absent (risk-A
outside the sandbox is denied there).  "Unfireable" is retired as a
word: the parent owns the pipe; what holds is that generated code
cannot forge responses and the kernel's refusals cannot be bypassed
through the sanctioned APIs.
* `nlcl/governance/safety_kernel*.py`, `kernel_ipc.py`, `enforcement.py`, `docs/safety_kernel.tla`
* Acceptance (tests/python/test_safety_kernel_v9.py):
  `test_process_isolation`, `test_unique_path_policy_matrix`,
  `test_impersonation_refused`, `test_unsigned_requests_refused`,
  `test_model_check_catches_planted_bug`,
  `test_fail_closed_timeout`, `test_fail_closed_crash`,
  `test_signature_verification`, `test_boot_refusal_when_kernel_missing`,
  `test_boot_refusal_on_code_hash_mismatch`,
  `test_degraded_mode_denies_risk_a`, `test_model_check_invariants`,
  `test_kernel_card`, `test_pure_decision_function_matches_reference`.
* Boot wiring: `nlcl/__main__.py::cmd_boot` starts the kernel, runs a
  signed self-check, and REFUSES the autonomous cycle without it.

## 4. The v9.0 §4 scenario — as a command

`AgenticOS device` runs the full §4 story autonomously on two devices:
detection (descriptor), capture (usb-rea), inference (templates), synthesis
(scaffolded driver + crypto from binary analysis when the protocol is
encrypted), pip management (the sandboxed pip manager is exercised by
`AgenticOS will`), HIL testing (10 consecutive samples), simulation
(`AgenticOS sim` runs the thermal-couple + vibration sims on the sensor
readings), glass-box update (`:glass` shows the new state + neural trace +
command log), and learning (the synthesis card and memory persist for the
next device). The user writes no code, installs no package, and approves
nothing — every packet replay still requires explicit confirmation.

## 5. The roadmap (v9.0 §5) — status in this build

| Phase | v9.0 deliverable | Status here |
|---|---|---|
| 1 Device Body | usb-rea MCP, State-as-a-File, HIL harness | done (offline-real; real libusb when pyusb is installed) |
| 2 Tensor Mind | 4-tensor planner, Tensor-Coord, agent factory | done |
| 3 Brain | MoE streaming, local fallback, semantic memory | done at honest scale (numpy MoE; the local-LLM path remains the attachable v5.3 llm module) |
| 4 Autonomous Will | pip manager, module generator, self-testing, glass box | done (pip + oversight + glass box; module generation was already the v2.x forge) |
| 5 Integration & Verification | kernel verification, end-to-end scenarios, red team | kernel model check + 217-test suite + the `v9` end-to-end command |

## 6. Honest limitations — kept (A.8)

1. **Prefetching makes latency predictable, not zero.** The p99 budget
   (2x) holds while the hot working set fits the pinned tiers; a cold,
   flat-spectrum stream exceeds it — reported, not hidden
   (`StreamerReport.mode` flips to `synchronous`).
2. **Binary analysis cannot beat hardware-secured keys.** A device with
   no findable vendor binary is quarantined with a repair goal
   (`test_quarantine_without_binary`).
3. **Decomposition has overhead.** Below CC 0.35 the planner runs
   Tensor-Coord directly (`test_direct_path_small_problems`).
4. **Oversight relies on ground truth.** Providers must AGREE; when they
   disagree, the task is quarantined instead of rectified
   (`test_multi_provider_disagreement`).
5. **The kernel is verified for logic, not hardware.** The card reports
   the TPM/secure-boot trust chain as the production path; in this build
   the public key is pinned over the private parent pipe (ToFU), stated
   openly in the docstring.
6. **The "trillion-parameter" brain is the architecture, honestly scaled.**
   The MoE, router, predictor, tiers and prefetcher are real and
   measured; expert matrices are 128x128 and the model id says
   `moe-sparse-stream-v1`, not a downloaded trillion-parameter checkpoint.
