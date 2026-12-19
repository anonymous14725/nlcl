"""Carbon scheduler: batch work into low-carbon windows (policy)."""
from __future__ import annotations


class CarbonScheduler:
    def __init__(self, grid_intensity: dict | None = None):
        self.intensity = grid_intensity or {"low": [0, 6], "mid": [6, 17], "high": [17, 24]}

    def window_for(self, hour: int) -> str:
        for name, (a, b) in self.intensity.items():
            if a <= hour < b:
                return name
        return "mid"

    def defer(self, hour: int, importance: str) -> bool:
        """Heavy non-urgent evolution work defers out of high-intensity hours."""
        if importance == "urgent":
            return False
        return self.window_for(hour) == "high"
