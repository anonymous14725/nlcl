use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum PartitionRole {
    #[default]
    Majority,
    Minority,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PartitionState {
    pub role: PartitionRole,
    pub updated_at: String,
}
