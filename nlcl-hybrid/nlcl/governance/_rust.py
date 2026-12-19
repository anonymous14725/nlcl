"""Governance plane — re-exports of the Rust governance components."""
from ..kernel._rust import rust  # noqa: F401

# The names the blueprint re-exports live on whichever backend is active.
# GateServiceG1G4 / GateServiceLG1LG4 / PyGateService / PyQuorum / PyAuditChain
# all come from nlcl_rust (or the pure-Python fallback plane).


def gates():
    r = rust()
    return {
        "G1G4": r.GateServiceG1G4,
        "LG1LG4": r.GateServiceLG1LG4,
        "Quorum": r.PyQuorum,
        "AuditChain": r.PyAuditChain,
    }


__all__ = ["gates", "rust"]
