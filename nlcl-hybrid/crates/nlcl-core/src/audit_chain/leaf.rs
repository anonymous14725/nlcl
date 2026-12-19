use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditLeaf {
    pub leaf_id: Uuid,
    pub skill_id: Uuid,
    pub tenant_id: String,
    pub admission_timestamp: String,
    pub candidate_digest: String,
    pub evidence_digest: String,
    pub gate_results: GateResults,
    pub formal_verification: String, // "not_required" | "TLA+_VERIFIED"
    pub risk_class: String,          // "A" | "B" | "C"
    pub human_approval: String,      // "not_required" | "approved_by:..."
    pub quorum_signatures: Vec<String>,
    pub target_agent: Uuid,
    pub splice_point: String,
    pub verdict: AdmissionVerdict,
    pub previous_leaf_hash: String,
    pub leaf_hash: String,           // blake3 of (previous_leaf_hash || serialized body)
}

impl Default for AuditLeaf {
    fn default() -> Self {
        Self {
            leaf_id: Uuid::new_v4(),
            skill_id: Uuid::new_v4(),
            tenant_id: "default".into(),
            admission_timestamp: String::new(),
            candidate_digest: String::new(),
            evidence_digest: String::new(),
            gate_results: GateResults::default(),
            formal_verification: "not_required".into(),
            risk_class: "C".into(),
            human_approval: "not_required".into(),
            quorum_signatures: vec![],
            target_agent: Uuid::new_v4(),
            splice_point: String::new(),
            verdict: AdmissionVerdict::PendingHuman,
            previous_leaf_hash: String::new(),
            leaf_hash: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GateResults {
    pub g1_anchor_replay: String,
    pub g2_model_integrity: String,
    pub g3_locked_rules: String,
    pub g4_utility: String,
    pub lg1_silent_error: String,
    pub lg2_nonsense_refusal: String,
    pub lg3_determinism: String,
    pub lg4_failure_ledger: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionVerdict {
    Admitted,
    Rejected,
    RolledBack,
    PendingHuman,
}
