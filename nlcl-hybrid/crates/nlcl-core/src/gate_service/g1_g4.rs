use serde::{Deserialize, Serialize};
use super::verdict::{GateVerdict, VerdictCode};

/// Context passed to the G1–G4 gates.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GateContext {
    pub candidate_digest: String,
    pub anchor_replay_fn: String,        // opaque handle for the replay function
    pub token_model_cosine_delta: f64,
    pub token_model_mse_delta: f64,
    pub touches_locked_rule: bool,
    pub utility_metric_before: f64,
    pub utility_metric_after: f64,
    pub utility_metric_name: String,
}

pub struct G1G4;

impl G1G4 {
    /// G1 — Anchor replay. Returns Pass iff replay verdicts identical.
    pub fn g1(ctx: &GateContext, replay_result: impl FnOnce(&str) -> bool) -> GateVerdict {
        let identical = replay_result(&ctx.anchor_replay_fn);
        if identical {
            GateVerdict { code: VerdictCode::Pass, gate: "G1".into(), detail: "anchor replay identical".into() }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "G1".into(), detail: "anchor replay diverged".into() }
        }
    }

    /// G2 — Model integrity (cosine drop <= 0.02, mse gain <= 0.02).
    pub fn g2(ctx: &GateContext) -> GateVerdict {
        let cosine_ok = -ctx.token_model_cosine_delta <= 0.02;
        let mse_ok = ctx.token_model_mse_delta <= 0.02;
        if cosine_ok && mse_ok {
            GateVerdict { code: VerdictCode::Pass, gate: "G2".into(), detail: "model integrity preserved".into() }
        } else {
            GateVerdict {
                code: VerdictCode::Reject,
                gate: "G2".into(),
                detail: format!("cosine_delta={:.4} mse_delta={:.4}", ctx.token_model_cosine_delta, ctx.token_model_mse_delta),
            }
        }
    }

    /// G3 — Locked rules untouched.
    pub fn g3(ctx: &GateContext) -> GateVerdict {
        if ctx.touches_locked_rule {
            GateVerdict { code: VerdictCode::Reject, gate: "G3".into(), detail: "touches locked rule".into() }
        } else {
            GateVerdict { code: VerdictCode::Pass, gate: "G3".into(), detail: "no locked rule touched".into() }
        }
    }

    /// G4 — Utility improvement.
    pub fn g4(ctx: &GateContext) -> GateVerdict {
        if ctx.utility_metric_after > ctx.utility_metric_before {
            GateVerdict {
                code: VerdictCode::Pass,
                gate: "G4".into(),
                detail: format!("{}: {:.4} -> {:.4}", ctx.utility_metric_name, ctx.utility_metric_before, ctx.utility_metric_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject,
                gate: "G4".into(),
                detail: format!("{}: {:.4} -> {:.4} (no improvement)", ctx.utility_metric_name, ctx.utility_metric_before, ctx.utility_metric_after),
            }
        }
    }

    /// Run all four gates; a single Reject rejects the candidate.
    pub fn evaluate(ctx: &GateContext, replay_result: impl FnOnce(&str) -> bool) -> Vec<GateVerdict> {
        vec![Self::g1(ctx, replay_result), Self::g2(ctx), Self::g3(ctx), Self::g4(ctx)]
    }
}
