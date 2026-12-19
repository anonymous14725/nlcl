"""Pure-Python Ed25519 (RFC 8032) for the fallback plane.

When PyNaCl is absent the fallback plane used to raise `RuntimeError:
pynacl is required` — the flagship fail-closed layer could not even run
in a bare environment (external review finding #8).  This module is the
fix: a compact, self-tested Ed25519 implementation over the same wire
format (32-byte seed / 32-byte public key / 64-byte signature), so the
audit chain, quorum and message bus keep REAL asymmetric signatures
with no third-party dependency.

Correctness policy — fail-closed, not assumed: at import time the
implementation is verified against the canonical RFC 8032 test vector
(empty message); any mismatch raises `Ed25519SelfTestError` and the
fallback refuses to sign.  Signing/verifying are ~2-4 ms (extended
homogeneous coordinates, one inversion per scalarmult).
"""
from __future__ import annotations

import hashlib
import secrets

# ---------------------------------------------------------------- curve
_Q = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _Q - 2, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _inv(x: int) -> int:
    return pow(x, _Q - 2, _Q)


def _xrecover(y: int) -> int:
    xx = ((y * y - 1) * _inv(_D * y * y + 1)) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = (x * _I) % _Q
    if (x * x - xx) % _Q != 0:
        raise ValueError("point not on curve")
    if x % 2 != 0:
        x = _Q - x                   # canonical even root (the RFC base point)
    return x


_BY = (4 * _inv(5)) % _Q
_BX = _xrecover(_BY)
_B_EXT = (_BX, _BY, 1, (_BX * _BY) % _Q)      # (X, Y, Z, T), x=X/Z, y=Y/Z
_IDENT = (0, 1, 1, 0)


def _ed_add(P, Q):
    """Twisted-Edwards addition (a = -1), complete — also valid as a
    doubling.  RFC 8032 reference formulas, extended coordinates."""
    X1, Y1, Z1, T1 = P
    X2, Y2, Z2, T2 = Q
    A = ((Y1 - X1) * (Y2 - X2)) % _Q
    B = ((Y1 + X1) * (Y2 + X2)) % _Q
    C = (2 * T1 * _D * T2) % _Q
    D = (2 * Z1 * Z2) % _Q
    E = (B - A) % _Q
    F = (D - C) % _Q
    G = (D + C) % _Q
    H = (B + A) % _Q
    return ((E * F) % _Q, (G * H) % _Q, (F * G) % _Q, (E * H) % _Q)


def _scalarmult(P_ext, e: int):
    Q = _IDENT
    for bit in bin(e)[2:]:
        Q = _ed_add(Q, Q)                       # double (complete law)
        if bit == "1":
            Q = _ed_add(Q, P_ext)
    return Q


def _encode(x: int, y: int) -> bytes:
    out = bytearray(y.to_bytes(32, "little"))
    out[31] = (out[31] & 0x7F) | ((x & 1) << 7)  # sign bit of x
    return bytes(out)


def _to_affine(P):
    zi = _inv(P[2])
    return (P[0] * zi) % _Q, (P[1] * zi) % _Q


def _decode(b32: bytes):
    if len(b32) != 32:
        return None
    y = int.from_bytes(b32, "little") & ((1 << 255) - 1)
    if y >= _Q:
        return None
    try:
        x = _xrecover(y)
    except ValueError:
        return None
    if x == 0 and (b32[31] >> 7) & 1:
        return None                              # sign=1 with x=0: invalid
    if (x & 1) != ((b32[31] >> 7) & 1):
        x = _Q - x
    if (-x * x + y * y - 1 - _D * x * x * y * y) % _Q != 0:
        return None
    return (x, y, 1, (x * y) % _Q)


def _eq_proj(P1, P2) -> bool:
    return ((P1[0] * P2[2] - P2[0] * P1[2]) % _Q == 0
            and (P1[1] * P2[2] - P2[1] * P1[2]) % _Q == 0)


# ------------------------------------------------------------- primitives
def _secret_expand(seed: bytes):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8                          # clear bits 0, 1, 255
    a |= (1 << 254)                              # set bit 254
    return a, h[32:]


def public_key(seed: bytes) -> bytes:
    a, _ = _secret_expand(seed)
    x, y = _to_affine(_scalarmult(_B_EXT, a))
    return _encode(x, y)


def sign(seed: bytes, msg: bytes) -> bytes:
    a, prefix = _secret_expand(seed)
    pk = public_key(seed)
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(),
                       "little") % _L
    rx, ry = _to_affine(_scalarmult(_B_EXT, r))
    R = _encode(rx, ry)
    k = int.from_bytes(hashlib.sha512(R + pk + msg).digest(), "little") % _L
    S = (r + k * a) % _L
    return R + S.to_bytes(32, "little")


def verify(pk: bytes, msg: bytes, sig: bytes) -> bool:
    if len(pk) != 32 or len(sig) != 64:
        return False
    A = _decode(pk)
    R = _decode(sig[:32])
    if A is None or R is None:
        return False
    S = int.from_bytes(sig[32:], "little")
    if S >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pk + msg).digest(),
                       "little") % _L
    # S*B == R + k*A  (projective compare — no inversions needed)
    return _eq_proj(_scalarmult(_B_EXT, S), _ed_add(R, _scalarmult(A, k)))


# ---------------------------------------------------------------- self-test
class Ed25519SelfTestError(RuntimeError):
    """The pure-Python Ed25519 failed its RFC 8032 vector — refuse to sign."""


def _self_test() -> None:
    # RFC 8032 §7.1 TEST 1 (the canonical empty-message vector)
    sk = bytes.fromhex(
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk_expect = bytes.fromhex(
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    sig_expect = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
    if public_key(sk) != pk_expect:
        raise Ed25519SelfTestError("ed25519 public key mismatch vs RFC 8032")
    if sign(sk, b"") != sig_expect:
        raise Ed25519SelfTestError("ed25519 signature mismatch vs RFC 8032")
    if not verify(pk_expect, b"", sig_expect):
        raise Ed25519SelfTestError("ed25519 verify failed on RFC 8032 vector")
    # roundtrip + tamper, on fresh random material
    seed = secrets.token_bytes(32)
    pk2 = public_key(seed)
    sig2 = sign(seed, b"audit leaf")
    if not verify(pk2, b"audit leaf", sig2):
        raise Ed25519SelfTestError("ed25519 roundtrip failed")
    if verify(pk2, b"audit leaf!", sig2):
        raise Ed25519SelfTestError("ed25519 accepted a tampered message")
    if sign(seed, b"audit leaf") != sig2:
        raise Ed25519SelfTestError("ed25519 signature is not deterministic")


_self_test()


# -------------------------------------------------- PyNaCl-shaped facade
class _PyVerifyKey:
    def __init__(self, vk_bytes: bytes):
        self._vk = vk_bytes

    def encode(self) -> bytes:
        return self._vk


class _PySigningKey:
    """Drop-in for `nacl.signing.SigningKey` (the parts the plane uses)."""

    def __init__(self, seed: bytes):
        if len(seed) != 32:
            raise ValueError("seed must be 32 bytes")
        self._seed = bytes(seed)
        self._vk = _PyVerifyKey(public_key(self._seed))

    @property
    def verify_key(self) -> _PyVerifyKey:
        return self._vk

    def sign(self, msg: bytes):
        sig = sign(self._seed, bytes(msg))

        class _Signed:
            signature = sig
        return _Signed()

    def encode(self) -> bytes:
        return self._seed
