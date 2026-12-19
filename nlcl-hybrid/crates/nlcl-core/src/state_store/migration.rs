use serde::{Deserialize, Serialize};
use sha2::Digest;
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationRequest {
    pub agent_id: Uuid,
    pub from_node: String,
    pub to_node: String,
    pub snapshot_seq: u64,
    pub verification_hash: String,
}

pub async fn migrate(
    req: &MigrationRequest,
    fetch_snapshot: impl Fn(Uuid, u64) -> Vec<u8>,
    transfer: impl Fn(&str, Vec<u8>) -> Result<()>,
    verify: impl Fn(&[u8], &str) -> bool,
) -> Result<()> {
    let bytes = fetch_snapshot(req.agent_id, req.snapshot_seq);
    let mut hasher = sha2::Sha256::new();
    hasher.update(&bytes);
    let actual = hex::encode(hasher.finalize());
    if actual != req.verification_hash {
        return Err(NlclError::StateStore(format!(
            "migration digest mismatch: expected {}, got {}",
            req.verification_hash, actual
        )));
    }
    transfer(&req.to_node, bytes.clone())?;
    if !verify(&bytes, &req.verification_hash) {
        return Err(NlclError::StateStore("target verification failed".into()));
    }
    Ok(())
}
