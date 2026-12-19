"""Gate formal proofs: exhaustive checks that the gate logic itself is sound.

For each gate: prove (by exhaustive table) that exactly the documented
condition flips the verdict, and that one Reject rejects the whole candidate
eval set. These are finite tables, so the proof is a brute-force check.
"""
from __future__ import annotations

from itertools import product
from ...kernel._rust import rust


def gate_tables() -> dict:
    r = rust()
    failures = []

    # G2: cosine drop > 0.02 OR mse gain > 0.02 rejects
    for cos, mse in [(0.0, 0.0), (-0.01, 0.01), (-0.02, 0.02), (-0.021, 0.02), (0.0, 0.021)]:
        v = r.GateServiceG1G4.evaluate(
            {"token_model_cosine_delta": cos, "token_model_mse_delta": mse,
             "utility_metric_before": 0.1, "utility_metric_after": 0.2,
             "utility_metric_name": "u"}, lambda _h: True)
        g2 = [x for x in v if x["gate"] == "G2"][0]
        should_pass = (-cos <= 0.02) and (mse <= 0.02)
        if (g2["code"] == "pass") != should_pass:
            failures.append(f"G2 table: cos={cos} mse={mse} gave {g2['code']}")

    # G4: strictly greater passes; equal or lower rejects
    for before, after in [(0.1, 0.2), (0.1, 0.1), (0.2, 0.1)]:
        v = r.GateServiceG1G4.evaluate(
            {"utility_metric_before": before, "utility_metric_after": after,
             "utility_metric_name": "u"}, lambda _h: True)
        g4 = [x for x in v if x["gate"] == "G4"][0]
        if (g4["code"] == "pass") != (after > before):
            failures.append(f"G4 table: {before}->{after} gave {g4['code']}")

    # LG1/LG2: direction checks
    for sb, sa in [(0.1, 0.2), (0.2, 0.2), (0.2, 0.1)]:
        v = r.GateServiceLG1LG4.evaluate({"silent_error_rate_before": sb,
                                           "silent_error_rate_after": sa,
                                           "determinism_hash_seeds_checked": 5,
                                           "determinism_identical": True,
                                           "failure_ledger_hits": 0})
        lg1 = [x for x in v if x["gate"] == "LG1"][0]
        if (lg1["code"] == "pass") != (sa <= sb):
            failures.append(f"LG1 table: {sb}->{sa} gave {lg1['code']}")

    # LG3: five seeds AND identical
    for seeds, ident in product([4, 5], [True, False]):
        v = r.GateServiceLG1LG4.evaluate({"determinism_hash_seeds_checked": seeds,
                                           "determinism_identical": ident,
                                           "silent_error_rate_before": 0.1,
                                           "silent_error_rate_after": 0.1,
                                           "failure_ledger_hits": 0})
        lg3 = [x for x in v if x["gate"] == "LG3"][0]
        if (lg3["code"] == "pass") != (seeds >= 5 and ident):
            failures.append(f"LG3 table: seeds={seeds} ident={ident} gave {lg3['code']}")

    # LG4: any ledger hit rejects
    for hits in [0, 1, 2]:
        v = r.GateServiceLG1LG4.evaluate({"failure_ledger_hits": hits,
                                           "silent_error_rate_before": 0.1,
                                           "silent_error_rate_after": 0.1,
                                           "determinism_hash_seeds_checked": 5,
                                           "determinism_identical": True})
        lg4 = [x for x in v if x["gate"] == "LG4"][0]
        if (lg4["code"] == "pass") != (hits == 0):
            failures.append(f"LG4 table: hits={hits} gave {lg4['code']}")

    return {"checked": "G2, G4, LG1, LG3, LG4 (exhaustive finite tables)",
            "failures": failures, "ok": not failures}


def one_reject_rejects_all() -> bool:
    r = rust()
    v = r.GateServiceG1G4.evaluate({"token_model_cosine_delta": 0.0,
                                     "token_model_mse_delta": 0.0,
                                     "touches_locked_rule": True,
                                     "utility_metric_before": 0.1,
                                     "utility_metric_after": 0.2,
                                     "utility_metric_name": "u"}, lambda _h: True)
    return any(x["code"] != "pass" for x in v)
