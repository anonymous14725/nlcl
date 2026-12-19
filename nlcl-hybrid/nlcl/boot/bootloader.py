"""Layer 0 — Boot & Recovery. Fail-closed at every step.

v2.0 boot sequence (Glass Box + LSME):
  0. POST: probe the real hardware, pick the tier (fail-soft)
  0b. login gate: the node's owner authenticates (fail-closed; install first)
  1. Load and verify the signed config (TOML profile)
  2. Replay the audit chain; refuse on any verification failure
  3. Recover state from the last verified snapshot (or cold-start)
  4. Health probe on Kernel + Language Path
  5. Register the environment-aware tool plane (the Body)
  6. Start the Live environment (vault/watcher/loader/swap — the Self)
  7. Any probe failure -> read-only safe mode
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..kernel._rust import rust
from ..kernel.lifecycle_manager import LifecycleManager
from ..kernel.health_monitor import HealthMonitor
from ..language_path.pipeline import SentencePipeline
from ..shared.models import BootConfig, SafeModeReason
from .config_loader import load_config
from .audit_replay import replay_audit
from .state_recovery import recover_state
from . import health_probe

log = logging.getLogger(__name__)


@dataclass
class BootResult:
    ok: bool
    safe_mode_reason: SafeModeReason | None
    config: BootConfig | None = None
    audit_chain: object | None = None
    lifecycle: LifecycleManager | None = None
    health: HealthMonitor | None = None
    pipeline: SentencePipeline | None = None
    state: dict | None = None
    backend: str = "rust"
    # v3.1: the body, the self, who is watching — and the L1 kernel
    user: str | None = None
    hardware: Any = None
    hardware_tier: str | None = None
    tools: dict | None = None
    live: Any = None
    hub: Any = None
    safety_kernel: Any = None
    post_lines: list[str] = field(default_factory=list)

    @property
    def language_path(self):
        return self.pipeline


def _audit_sink(audit_chain, hub=None):
    """Tool/vault events land on the signed chain and the live trace."""
    def sink(event: dict):
        try:
            audit_chain.append({k: v for k, v in event.items()
                                if isinstance(v, (str, int, float, bool, list,
                                                  dict, type(None)))})
        except Exception:                                       # noqa: BLE001
            pass
        if hub is not None and isinstance(event, dict):
            hub.emit("tools" if "tool" in event.get("type", "") else "vault",
                     event.get("type", "event"),
                     {k: v for k, v in event.items()
                      if isinstance(v, (str, int, float, bool, list, dict))})
    return sink


def boot(config_path: Path, *, require_auth: bool = False,
         username: str | None = None, password: str | None = None,
         profile_override: HardwareProfileLike = None,
         start_live: bool = True, monitoring_window_s: float = 24 * 3600.0,
         auth_home: Path | None = None):
    """Full boot sequence. Fail-closed at every step."""
    from ..kernel._rust import backend

    # 0. POST — the machine is read before anything else
    from ..hardware import probe_hardware, tier_for
    hw = profile_override or probe_hardware()
    hardware_tier = tier_for(hw)
    post = ["POST: " + ln for ln in hw.post_lines()]
    post.append(f"POST: hardware tier '{hardware_tier}'")
    # L3 discovery: enumerate real USB devices when pyusb + a backend
    # are present (scan_devices used to be dead code — never wired in)
    from ..device import scan_devices
    try:
        usb_devices = scan_devices()
    except Exception:                                      # noqa: BLE001
        usb_devices = []
    if usb_devices:
        post.append(f"POST: usb devices: {len(usb_devices)} "
                    f"([{usb_devices[0].vid}:{usb_devices[0].pid}] "
                    f"{usb_devices[0].manufacturer} …)")
    else:
        post.append("POST: usb devices: 0 "
                    "(pyusb/backend not present — device synthesis runs "
                    "on connected hardware only)")

    # 0b. login gate (fail-closed: no owner, no boot)
    user_name = None
    if require_auth:
        from ..security.accounts import UserStore, AccountError
        store = UserStore(auth_home or Path(".nlcl"))
        if not store.installed:
            log.error("no user account installed; run 'python -m nlcl install'")
            return BootResult(False, SafeModeReason.AUTH_REQUIRED,
                              backend=backend(), hardware=hw,
                              hardware_tier=hardware_tier, post_lines=post)
        try:
            user = store.verify(username or "", password or "")
            user_name = user.username
        except AccountError as e:
            log.error("login failed: %s", e)
            return BootResult(False, SafeModeReason.AUTH_REQUIRED,
                              backend=backend(), hardware=hw,
                              hardware_tier=hardware_tier, post_lines=post)

    # 1. config
    try:
        cfg = load_config(Path(config_path))
    except Exception as e:                                  # noqa: BLE001
        log.error("bad config: %s", e)
        return BootResult(False, SafeModeReason.BAD_CONFIG, backend=backend(),
                          hardware=hw, hardware_tier=hardware_tier,
                          post_lines=post, user=user_name)
    if cfg.profile == "default":
        cfg.tier = hardware_tier            # auto profile: the hardware decides

    # 2. audit chain replay (fail-closed)
    from .secrets import resolve_signing_key, WeakKeyError
    try:
        signing_key = resolve_signing_key(cfg.audit_signing_key_hex,
                                         Path(cfg.home))
    except WeakKeyError as e:
        # a shipped/known-weak key is a hard boot failure: anyone with
        # the repo could forge audit leaves (external-review finding #1)
        log.error("refusing to boot: %s", e)
        return BootResult(False, SafeModeReason.BAD_CONFIG, cfg,
                          backend=backend(), hardware=hw,
                          hardware_tier=hardware_tier, post_lines=post,
                          user=user_name)
    audit = rust().PyAuditChain.open(cfg.audit_chain_path, signing_key)
    ok, err = replay_audit(audit)
    if not ok:
        log.error("audit chain replay failed (%s); refusing to boot evolution", err)
        return BootResult(False, SafeModeReason.AUDIT_CHAIN_INVALID, cfg,
                          audit_chain=audit, backend=backend(), hardware=hw,
                          hardware_tier=hardware_tier, post_lines=post,
                          user=user_name)

    # 3. state recovery (snapshot, else cold start)
    state = recover_state(cfg.state_dir)

    # 4. health probe
    lifecycle = LifecycleManager(audit_chain=audit, state_dir=cfg.state_dir)
    health = HealthMonitor()
    pipeline = SentencePipeline(home=cfg.home, tier=cfg.tier)
    try:
        if state is not None:
            pipeline.state.from_dict(state.get("state", {}))
    except Exception:                                      # noqa: BLE001
        health.report("language_path", False, "state recovery failed")

    lp_ok = health_probe.probe_language_path(pipeline)
    k_ok = health_probe.probe_kernel(lifecycle, health)
    health.report("language_path", lp_ok, "probe sentences" if lp_ok else "probe failed")
    health.report("kernel", k_ok, "streams writable" if k_ok else "kernel probe failed")

    # 5. the Body: environment-aware tool plane, wired to chain + trace
    from ..live.trace import TraceHub
    from ..kernel.tools import build_tool_plane
    from ..governance import enforcement
    hub = TraceHub()
    sink = _audit_sink(audit, hub)
    # boot the Safety Kernel and install it as THE process-wide gate:
    # from here on, sandbox spawns, pip installs, USB replays and
    # generated-driver execution all ask L1 (external-review finding #3)
    safety = None
    from ..governance.safety_kernel import SafetyKernel
    safety = SafetyKernel()
    safety_started = safety.start()
    if not safety_started:
        log.warning("Safety Kernel failed to boot — every dangerous "
                    "operation will be refused (fail-closed, A.6.6)")
    enforcement.set_shared_kernel(safety)
    post.append(f"POST: safety kernel "
                + ("running (signed IPC, fail-closed)" if safety_started
                   else "FAILED — fail-closed mode"))
    tool_plane = build_tool_plane(
        node_key_hex=signing_key, hardware_profile=hw,
        modules=pipeline.modules, state=pipeline.state,
        home=Path(cfg.home), username=user_name, audit_sink=sink,
        trace_sink=hub.sink("tools"),
        principal=f"user:{user_name}" if user_name else "agent")
    pipeline.attach_tools(tool_plane, hub)

    # 6. the Self: the live environment (vault -> loader -> swap)
    live_env = None
    if start_live:
        try:
            from ..live.environment import LiveEnvironment
            live_env = LiveEnvironment(
                Path(cfg.home), pipeline.state,
                capability_checker=tool_plane["capabilities"].vault_checker(),
                audit_sink=sink, hub=hub,
                monitoring_window_s=monitoring_window_s)
        except Exception as e:                              # noqa: BLE001
            log.warning("live environment unavailable: %s", e)

    # 7. safe mode on any probe failure
    if not (lp_ok and k_ok):
        log.warning("boot health probe failed; entering safe mode")
        return BootResult(False, SafeModeReason.HEALTH_PROBE_FAILED, cfg, audit,
                          lifecycle, health, pipeline, state, backend(),
                          user=user_name, hardware=hw,
                          hardware_tier=hardware_tier, tools=tool_plane,
                          live=live_env, hub=hub, post_lines=post,
                          safety_kernel=safety)

    log.info("NLCL v3.1 booted (backend=%s, profile=%s, user=%s, tools=%d, "
             "safety_kernel=%s)",
             backend(), cfg.profile, user_name or "agent",
             len(tool_plane["registry"].tools), safety_started)
    return BootResult(True, None, cfg, audit, lifecycle, health, pipeline,
                      state, backend(), user=user_name, hardware=hw,
                      hardware_tier=hardware_tier, tools=tool_plane,
                      live=live_env, hub=hub, post_lines=post,
                      safety_kernel=safety)


# forward reference kept textual to avoid a hardware import at module import
HardwareProfileLike = Any
