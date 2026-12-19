"""AgenticOS — the NLCL hybrid AgentOS v3.1 (architecture v9.0).

Rust owns execution and cryptographic invariants; Python owns policy,
learning, and diagnosis. Every Rust<->Python boundary is explicit, signed,
and versioned (see nlcl.kernel._rust).

v3.1 integrates the Omni-Device Autonomous architecture (v9.0) and
Appendix A's five countermeasures — seven layers, on the honest footing
the external v3.0 review forced (per-install keys, signed and
channel-bound kernel IPC, real gate measurements, subprocess-only
execution of generated drivers):
  L1 governance/safety_kernel — the process-isolated kernel: separate
     process, signed IPC with per-session request keys, channel-bound
     principals (impersonation refused), fail-closed, decision logic
     model-checked against an independent oracle (A.6)
  L2 brain/  — the sparse MoE core streaming experts from NVMe with a
     router predictor, tiered cache and double-buffered prefetch;
     research-scale (~8.4M params) with honest prediction-quality
     metrics (A.2)
  L3 device/ — the USB body: usb-rea capture/diff/infer/scaffold/replay,
     binary-analysis escalation with EXTRACTED (not assumed) KDF inputs,
     State-as-a-File, HIL validation in a subprocess runner (A.3)
  L4 tensor_mind/ — 4-tensor attention planning, CP-decomposed Tensor-
     Coord, hierarchical decomposition, the agent factory (A.4)
  L5 simmath/ — the physics + symbolic engine (PyBullet/SymPy when
     installed; real built-in integrator/parser otherwise)
  L6 will/  — the autonomous pip manager (kernel-gated) and the Automated
     Oversight self-correction loop with signed success criteria (A.5)
  L7 glassbox/ — tensor state viewer, unconscious neural trace, the
     Merkle-rooted command log the user audits

The system may change itself, but never without a witness; it may act
autonomously, but never around the kernel.
"""
__version__ = "3.1.0"
