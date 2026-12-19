"""Fallback gate service: G1–G4 and LG1–LG4 with the same thresholds as Rust."""
from __future__ import annotations

_DEFAULT_G = {"candidate_digest": "", "anchor_replay_fn": "", "token_model_cosine_delta": 0.0,
              "token_model_mse_delta": 0.0, "touches_locked_rule": False,
              "utility_metric_before": 0.0, "utility_metric_after": 0.0, "utility_metric_name": ""}

_DEFAULT_LG = {"silent_error_rate_before": 0.0, "silent_error_rate_after": 0.0,
               "nonsense_refusal_before": 0.0, "nonsense_refusal_after": 0.0,
               "determinism_hash_seeds_checked": 0, "determinism_identical": False,
               "failure_ledger_hits": 0}


class GateServiceG1G4:
    @staticmethod
    def evaluate(ctx: dict, replay_fn) -> list[dict]:
        c = dict(_DEFAULT_G)
        c.update(ctx or {})
        verdicts = []
        verdicts.append(GateServiceG1G4._v("Pass" if replay_fn(c["anchor_replay_fn"]) else "Reject", "G1",
                                           "anchor replay identical" if replay_fn(c["anchor_replay_fn"])
                                           else "anchor replay diverged"))
        cosine_ok = -float(c["token_model_cosine_delta"]) <= 0.02
        mse_ok = float(c["token_model_mse_delta"]) <= 0.02
        verdicts.append(GateServiceG1G4._v("Pass" if cosine_ok and mse_ok else "Reject", "G2",
                                           "model integrity preserved" if cosine_ok and mse_ok
                                           else f"cosine_delta={c['token_model_cosine_delta']:.4f}"
                                                f" mse_delta={c['token_model_mse_delta']:.4f}"))
        verdicts.append(GateServiceG1G4._v("Reject" if c["touches_locked_rule"] else "Pass", "G3",
                                           "touches locked rule" if c["touches_locked_rule"]
                                           else "no locked rule touched"))
        ok4 = float(c["utility_metric_after"]) > float(c["utility_metric_before"])
        verdicts.append(GateServiceG1G4._v("Pass" if ok4 else "Reject", "G4",
                                           f"{c['utility_metric_name']}: {c['utility_metric_before']:.4f} ->"
                                           f" {c['utility_metric_after']:.4f}" + ("" if ok4 else " (no improvement)")))
        return verdicts

    @staticmethod
    def _v(code, gate, detail) -> dict:
        return {"code": code.lower(), "gate": gate, "detail": detail}


class GateServiceLG1LG4:
    @staticmethod
    def evaluate(ctx: dict) -> list[dict]:
        c = dict(_DEFAULT_LG)
        c.update(ctx or {})
        v = GateServiceG1G4._v
        out = []
        ok1 = c["silent_error_rate_after"] <= c["silent_error_rate_before"]
        out.append(v("Pass" if ok1 else "Reject", "LG1",
                    f"silent-error {c['silent_error_rate_before']:.4f} -> {c['silent_error_rate_after']:.4f}"))
        ok2 = c["nonsense_refusal_after"] >= c["nonsense_refusal_before"]
        out.append(v("Pass" if ok2 else "Reject", "LG2",
                    f"nonsense refusal {c['nonsense_refusal_before']:.4f} -> {c['nonsense_refusal_after']:.4f}"))
        ok3 = c["determinism_identical"] and c["determinism_hash_seeds_checked"] >= 5
        out.append(v("Pass" if ok3 else "Reject", "LG3",
                    f"deterministic across {c['determinism_hash_seeds_checked']} seeds" if ok3
                    else f"non-deterministic or <5 seeds ({c['determinism_hash_seeds_checked']})"))
        ok4 = c["failure_ledger_hits"] == 0
        out.append(v("Pass" if ok4 else "Reject", "LG4",
                    "no failure-ledger guard triggered" if ok4
                    else f"{c['failure_ledger_hits']} failure-ledger guard(s) triggered"))
        return out
