"""KernelGate — the wiring that makes L1 matter (Countermeasure 5.5).

The v3.0 review's sharpest architectural finding: the Safety Kernel
existed, booted once, and was then consulted by NOTHING — sandbox,
pip, USB and the vault never asked it anything, so "the kernel says
no" could not stop any operation.  This module closes that gap.

One process-wide gate:

    from nlcl.governance.enforcement import gate
    ok, why = gate().ask(principal="agent", action="pip install numpy",
                         capability="pip", risk_class="B",
                         resource={"package": "numpy"})

`gate()` lazily boots the REAL kernel subprocess on first use and
caches it (one per process; boot() takes it over for production runs
via `set_shared_kernel`).  `require(...)` raises PermissionError on
DENY — the sanctioned API paths call it right before the dangerous
step, so a refusal is impossible to ignore:

  * Dispatcher.dispatch_op        -> proc.spawn / code.exec tools
  * PipManager.install            -> pip  (capability 'pip', risk B)
  * usb_rea.replay_packet         -> usb   (risk B; confirmed required)
  * DriverSynthesisPipeline       -> code.exec for generated drivers
  * boot (LiveEnvironment + tool plane) -> carries the gate end-to-end

If no kernel can be booted, `gate()` returns a fail-closed gate that
DENIES everything dangerous — never a permissive default.
"""
from __future__ import annotations

import threading


class _FailClosedKernel:
    """Stands in when no real kernel process can be booted: DENY always.

    The dangerous classes are never served without the kernel — this is
    the fail-closed rule of A.6.6 applied to wiring, not just IPC."""

    def __init__(self, reason: str = "Safety Kernel not booted"):
        self.reason = reason
        self.halted = True
        self.decisions: list[dict] = []

    def request(self, principal: str, action: str, capability: str,
                risk_class: str = "A", resource: dict | None = None
                ) -> tuple[str, str]:
        return "DENY", f"fail-closed: {self.reason} — {action!r} refused"


class KernelGate:
    """Thin adapter: one `ask`/`require` surface over a SafetyKernel."""

    def __init__(self, kernel):
        self.kernel = kernel

    # ---------------------------------------------------------------- ask
    def ask(self, principal: str, action: str, capability: str,
            risk_class: str = "A", resource: dict | None = None
            ) -> tuple[bool, str]:
        decision, reason = self.kernel.request(
            principal, action, capability, risk_class, resource or {})
        return decision == "ALLOW", reason

    def require(self, principal: str, action: str, capability: str,
                risk_class: str = "A", resource: dict | None = None) -> str:
        """Raises PermissionError unless the kernel says ALLOW."""
        ok, reason = self.ask(principal, action, capability, risk_class,
                              resource)
        if not ok:
            raise PermissionError(
                f"kernel refused {action!r} ({capability}/{risk_class}): "
                f"{reason}")
        return reason

    def close(self) -> None:
        shut = getattr(self.kernel, "shutdown", None)
        if callable(shut):
            shut()


_LOCK = threading.Lock()
_SHARED: KernelGate | None = None


def set_shared_kernel(kernel_or_gate) -> KernelGate:
    """boot() installs the kernel it started; tests inject their own."""
    global _SHARED
    with _LOCK:
        _SHARED = kernel_or_gate if isinstance(kernel_or_gate, KernelGate) \
            else KernelGate(kernel_or_gate)
        return _SHARED


def clear_shared_kernel() -> None:
    global _SHARED
    with _LOCK:
        if _SHARED is not None:
            _SHARED.close()
        _SHARED = None


def get_shared_kernel():
    """The shared SafetyKernel, or None (tests may replace it)."""
    with _LOCK:
        return None if _SHARED is None else _SHARED.kernel


def gate() -> KernelGate:
    """The process-wide gate; boots the real kernel on first use."""
    global _SHARED
    with _LOCK:
        if _SHARED is not None:
            return _SHARED
        from .safety_kernel import SafetyKernel
        k = SafetyKernel()
        if not k.start():
            k = _FailClosedKernel("Safety Kernel failed to boot")
        _SHARED = KernelGate(k)
        return _SHARED
