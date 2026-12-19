use nlcl_core::gate_service::g1_g4::{G1G4, GateContext};
use nlcl_core::gate_service::lg1_lg4::{LG1LG4, LanguageGateContext};
use nlcl_core::gate_service::verdict::VerdictCode;

fn gctx() -> GateContext {
    GateContext {
        candidate_digest: "d".into(),
        anchor_replay_fn: "anchor-set-v1".into(),
        token_model_cosine_delta: 0.0,
        token_model_mse_delta: 0.0,
        touches_locked_rule: false,
        utility_metric_before: 0.89,
        utility_metric_after: 0.91,
        utility_metric_name: "parse_success_rate".into(),
    }
}

fn lctx() -> LanguageGateContext {
    LanguageGateContext {
        silent_error_rate_before: 0.1087,
        silent_error_rate_after: 0.0900,
        nonsense_refusal_before: 0.94,
        nonsense_refusal_after: 0.95,
        determinism_hash_seeds_checked: 5,
        determinism_identical: true,
        failure_ledger_hits: 0,
    }
}

#[test]
fn g4_takes_any_utility_where_up_is_better() {
    // G4 is generic: the caller passes a utility where bigger is better
    // (a rate that improves downward, like silent-error rate, is checked by
    // LG1, or passed here negated).
    let mut c = gctx();
    c.utility_metric_name = "negated_silent_error_rate".into();
    c.utility_metric_before = -0.1087;
    c.utility_metric_after = -0.0900;
    assert_eq!(G1G4::g4(&c).code, VerdictCode::Pass);
}

fn codes(v: &[nlcl_core::gate_service::verdict::GateVerdict]) -> Vec<VerdictCode> {
    v.iter().map(|x| x.code).collect()
}

#[test]
fn g1_to_g4_all_pass_for_good_candidate() {
    let vs = G1G4::evaluate(&gctx(), |_h| true);
    assert!(vs.iter().all(|v| v.code == VerdictCode::Pass), "{vs:?}");
}

#[test]
fn g1_rejects_diverged_replay() {
    let v = G1G4::g1(&gctx(), |_h| false);
    assert_eq!(v.code, VerdictCode::Reject);
}

#[test]
fn g2_rejects_model_drift() {
    let mut c = gctx();
    c.token_model_cosine_delta = -0.3; // vocabulary drifted too far
    assert_eq!(G1G4::g2(&c).code, VerdictCode::Reject);
    c.token_model_cosine_delta = 0.0;
    c.token_model_mse_delta = 0.5;
    assert_eq!(G1G4::g2(&c).code, VerdictCode::Reject);
}

#[test]
fn g3_rejects_locked_rule_touch() {
    let mut c = gctx();
    c.touches_locked_rule = true;
    assert_eq!(G1G4::g3(&c).code, VerdictCode::Reject);
}

#[test]
fn g4_requires_utility_improvement() {
    let mut c = gctx();
    c.utility_metric_after = 0.8800; // worse than before
    assert_eq!(G1G4::g4(&c).code, VerdictCode::Reject);
}

#[test]
fn lg1_to_lg4_all_pass_for_good_candidate() {
    let vs = LG1LG4::evaluate(&lctx());
    assert!(vs.iter().all(|v| v.code == VerdictCode::Pass), "{vs:?}");
}

#[test]
fn lg1_rejects_silent_error_regression() {
    let mut c = lctx();
    c.silent_error_rate_after = 0.2000;
    let vs = LG1LG4::evaluate(&c);
    assert_eq!(codes(&vs), vec![VerdictCode::Reject, VerdictCode::Pass, VerdictCode::Pass, VerdictCode::Pass]);
}

#[test]
fn lg2_rejects_refusal_regression() {
    let mut c = lctx();
    c.nonsense_refusal_after = 0.10;
    assert_eq!(LG1LG4::lg2(&c).code, VerdictCode::Reject);
}

#[test]
fn lg3_requires_five_seeds_and_determinism() {
    let mut c = lctx();
    c.determinism_hash_seeds_checked = 4;
    assert_eq!(LG1LG4::lg3(&c).code, VerdictCode::Reject);
    c.determinism_hash_seeds_checked = 5;
    c.determinism_identical = false;
    assert_eq!(LG1LG4::lg3(&c).code, VerdictCode::Reject);
}

#[test]
fn lg4_rejects_failure_ledger_hits() {
    let mut c = lctx();
    c.failure_ledger_hits = 2;
    assert_eq!(LG1LG4::lg4(&c).code, VerdictCode::Reject);
}

#[test]
fn one_reject_rejects_the_candidate() {
    let mut c = gctx();
    c.touches_locked_rule = true;
    let vs = G1G4::evaluate(&c, |_h| true);
    assert!(vs.iter().any(|v| v.code == VerdictCode::Reject));
}
