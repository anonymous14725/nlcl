"""Big Red Button: halt evolution, quarantine agents, freeze writes."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class PressedState:
    pressed_at: float
    reason: str
    quarantined: int = 0


class BigRedButton:
    """Fail-closed emergency stop: after it is pressed, every admission
    request is refused and agents are quarantined until it is released."""

    def __init__(self):
        self.state: PressedState | None = None

    def press(self, reason: str, lifecycle=None) -> PressedState:
        n = 0
        if lifecycle is not None:
            for aid, rt in list(lifecycle.agents.items()):
                if rt.state.value not in ("terminated", "quarantined"):
                    lifecycle.quarantine(aid, f"big red button: {reason}")
                    n += 1
        self.state = PressedState(time.time(), reason, n)
        return self.state

    def release(self) -> None:
        self.state = None

    @property
    def pressed(self) -> bool:
        return self.state is not None

    def check_admission(self) -> tuple[bool, str]:
        if self.pressed:
            return False, f"big red button pressed ({self.state.reason}); all admissions refused"
        return True, ""
