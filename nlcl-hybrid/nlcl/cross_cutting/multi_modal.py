"""Multi-modal (§10.15): image/audio/video tensors — honest stub.

Encoders are not implemented (see limitations §10.4); the slot exists so the
tensor buffer shape is already multimodal-ready.
"""
from __future__ import annotations

SUPPORTED = ("text",)          # honest: only text today


class MultiModal:
    def can_encode(self, modality: str) -> bool:
        return modality in SUPPORTED

    def encode(self, modality: str, payload) -> "list[float] | None":
        if not self.can_encode(modality):
            return None
        if isinstance(payload, str):
            return [float(min(ord(c), 255)) for c in payload[:64]]
        return None
