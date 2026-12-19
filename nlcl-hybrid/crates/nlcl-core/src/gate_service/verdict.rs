use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GateVerdict {
    pub code: VerdictCode,
    pub gate: String,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerdictCode {
    Pass,
    Reject,
    Inconclusive,
}

pub type GateResult = std::result::Result<GateVerdict, String>;
