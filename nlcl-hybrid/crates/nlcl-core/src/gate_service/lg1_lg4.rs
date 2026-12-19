use serde::{Deserialize, Serialize};
use super::verdict::{GateVerdict, VerdictCode};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LanguageGateContext {
    pub silent_error_rate_before: f64,
    pub silent_error_rate_after: f64,
    pub nonsense_refusal_before: f64,
    pub nonsense_refusal_after: f64,
    pub determinism_hash_seeds_checked: usize,
    pub determinism_identical: bool,
    pub failure_ledger_hits: usize,
}

pub struct LG1LG4;

impl LG1LG4 {
    pub fn lg1(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.silent_error_rate_after <= ctx.silent_error_rate_before {
            GateVerdict {
                code: VerdictCode::Pass, gate: "LG1".into(),
                detail: format!("silent-error {:.4} -> {:.4}", ctx.silent_error_rate_before, ctx.silent_error_rate_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject, gate: "LG1".into(),
                detail: format!("silent-error regressed {:.4} -> {:.4}", ctx.silent_error_rate_before, ctx.silent_error_rate_after),
            }
        }
    }

    pub fn lg2(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.nonsense_refusal_after >= ctx.nonsense_refusal_before {
            GateVerdict {
                code: VerdictCode::Pass, gate: "LG2".into(),
                detail: format!("nonsense refusal {:.4} -> {:.4}", ctx.nonsense_refusal_before, ctx.nonsense_refusal_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject, gate: "LG2".into(),
                detail: format!("nonsense refusal regressed {:.4} -> {:.4}", ctx.nonsense_refusal_before, ctx.nonsense_refusal_after),
            }
        }
    }

    pub fn lg3(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.determinism_identical && ctx.determinism_hash_seeds_checked >= 5 {
            GateVerdict { code: VerdictCode::Pass, gate: "LG3".into(), detail: format!("deterministic across {} seeds", ctx.determinism_hash_seeds_checked) }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "LG3".into(), detail: format!("non-deterministic or <5 seeds ({})", ctx.determinism_hash_seeds_checked) }
        }
    }

    pub fn lg4(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.failure_ledger_hits == 0 {
            GateVerdict { code: VerdictCode::Pass, gate: "LG4".into(), detail: "no failure-ledger guard triggered".into() }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "LG4".into(), detail: format!("{} failure-ledger guard(s) triggered", ctx.failure_ledger_hits) }
        }
    }

    /// Run all four language gates; a single Reject rejects the candidate.
    pub fn evaluate(ctx: &LanguageGateContext) -> Vec<GateVerdict> {
        vec![Self::lg1(ctx), Self::lg2(ctx), Self::lg3(ctx), Self::lg4(ctx)]
    }
}
