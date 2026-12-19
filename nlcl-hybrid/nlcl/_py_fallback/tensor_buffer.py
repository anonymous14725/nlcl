"""Fallback tensor buffer: same capsule format (magic + dims + LE f32) as the Rust core,
numpy import/export when numpy is present, power-iteration spectral projection."""
from __future__ import annotations

import math
import struct

MAGIC = b"NLCLDLPA"


class PyTensorBuffer:
    def __init__(self, ds: int, dm: int, e: int):
        self.data = [0.0] * (ds * dm * e)
        self.shape = (ds, dm, e)

    @staticmethod
    def from_numpy(array) -> "PyTensorBuffer":
        shape = array.shape
        b = PyTensorBuffer(shape[0], shape[1], shape[2])
        b.data = [float(x) for x in array.reshape(-1)]
        return b

    def to_numpy(self):
        import numpy as np
        return np.asarray(self.data, dtype=np.float32).reshape(self.shape)

    def get(self, i, j, k) -> float:
        ds, dm, e = self.shape
        if i >= ds or j >= dm or k >= e:
            raise IndexError(f"index ({i},{j},{k}) out of bounds {self.shape!r}")
        return self.data[self._idx(i, j, k)]

    def set(self, i, j, k, v) -> None:
        ds, dm, e = self.shape
        if i >= ds or j >= dm or k >= e:
            raise IndexError(f"index ({i},{j},{k}) out of bounds {self.shape!r}")
        self.data[self._idx(i, j, k)] = float(v)

    def _idx(self, i, j, k) -> int:
        _, dm, e = self.shape
        return i * dm * e + j * e + k

    def shape(self):
        return self.shape

    def frobenius_norm(self) -> float:
        return math.sqrt(sum(x * x for x in self.data))

    def to_dlpack_bytes(self) -> bytes:
        out = MAGIC + struct.pack("<IIII", 1, *self.shape)
        out += struct.pack("<" + "f" * len(self.data), *self.data)
        return out

    def dlpack_digest(self) -> str:
        import hashlib
        return hashlib.blake2b(self.to_dlpack_bytes(), digest_size=32).hexdigest()

    @staticmethod
    def from_dlpack_bytes(bs: bytes) -> "PyTensorBuffer":
        if len(bs) < 24 or bs[:8] != MAGIC:
            raise ValueError("bad DLPack capsule magic")
        ver, ds, dm, e = struct.unpack("<IIII", bs[8:24])
        n = ds * dm * e
        if len(bs) != 24 + n * 4:
            raise ValueError("bad DLPack capsule length")
        data = list(struct.unpack("<" + "f" * n, bs[24:]))
        b = PyTensorBuffer(ds, dm, e)
        b.data = data
        return b


class PyBufferTransition:
    def __init__(self, matrix: list, e: int, clip: float):
        self.transition = [float(x) for x in matrix]
        self.e = e
        self.clip = clip

    @staticmethod
    def new(matrix=None, identity_e=None, clip=1.0) -> "PyBufferTransition":
        if matrix is not None:
            e = int(round(math.sqrt(len(matrix))))
            if e * e != len(matrix):
                raise ValueError("matrix must be E×E (flat row-major)")
            return PyBufferTransition(matrix, e, clip)
        if identity_e is not None:
            e = int(identity_e)
            m = [0.0] * (e * e)
            for i in range(e):
                m[i * e + i] = 1.0
            return PyBufferTransition(m, e, clip)
        raise ValueError("pass either matrix or identity_e")

    def e(self) -> int:
        return self.e

    def _m(self, r, c) -> float:
        return self.transition[r * self.e + c]

    def step(self, prev: PyTensorBuffer, new: PyTensorBuffer) -> PyTensorBuffer:
        if prev.shape != new.shape or prev.shape[2] != self.e:
            raise ValueError(f"shape mismatch prev {prev.shape} vs new {new.shape}")
        ds, dm, e = prev.shape
        out = PyTensorBuffer(ds, dm, e)
        for i in range(ds):
            for j in range(dm):
                for k in range(e):
                    acc = sum(prev.data[prev._idx(i, j, m)] * self._m(m, k) for m in range(e))
                    acc += new.data[new._idx(i, j, k)]
                    out.data[i * dm * e + j * e + k] = max(0.0, acc)
        return out

    def sigma_max(self) -> float:
        e = self.e
        if e == 0:
            return 0.0
        v = [1.0] * e
        norm = math.sqrt(sum(abs(x) for x in v))
        v = [x / norm for x in v] if norm else v
        sigma = 0.0
        for _ in range(64):
            w = []
            for r in range(e):
                acc = 0.0
                for c in range(e):
                    tt = sum(self._m(k, r) * self._m(k, c) for k in range(e))
                    acc += tt * v[c]
                w.append(acc)
            n = math.sqrt(sum(x * x for x in w))
            if n == 0.0:
                break
            sigma = math.sqrt(n)
            v = [x / n for x in w]
        return sigma

    def project_contraction(self) -> "PyBufferTransition":
        s = self.sigma_max()
        scale = (self.clip / s) if s > 0 and self.clip / s < 1.0 else 1.0
        return PyBufferTransition([x * scale for x in self.transition], self.e, self.clip)

    def matrix(self) -> list:
        return list(self.transition)
