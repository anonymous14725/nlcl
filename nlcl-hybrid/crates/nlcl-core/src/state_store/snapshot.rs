use std::path::PathBuf;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use crate::error::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub agent_id: Uuid,
    pub seq: u64,
    pub content_hash: String,
    pub state: serde_json::Value,
    pub created_at: String,
}

#[derive(Debug)]
pub struct SnapshotManager {
    dir: PathBuf,
}

impl SnapshotManager {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub async fn save(&self, snap: &Snapshot) -> Result<PathBuf> {
        let mut hasher = Sha256::new();
        hasher.update(snap.content_hash.as_bytes());
        hasher.update(snap.created_at.as_bytes());
        let hash_hex = hex::encode(hasher.finalize());
        let path = self.dir.join(format!("{}-{}.json", snap.agent_id, &hash_hex[..16]));
        tokio::fs::create_dir_all(&self.dir).await?;
        let tmp = path.with_extension("tmp");
        tokio::fs::write(&tmp, serde_json::to_vec_pretty(snap)?).await?;
        tokio::fs::rename(&tmp, &path).await?;
        Ok(path)
    }

    pub async fn load(&self, agent_id: &Uuid) -> Result<Option<Snapshot>> {
        let mut entries = match tokio::fs::read_dir(&self.dir).await {
            Ok(e) => e,
            Err(_) => return Ok(None),
        };
        let mut best: Option<Snapshot> = None;
        while let Some(entry) = entries.next_entry().await? {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with(&format!("{agent_id}-")) || !name.ends_with(".json") {
                continue;
            }
            let bytes = tokio::fs::read(entry.path()).await?;
            if let Ok(snap) = serde_json::from_slice::<Snapshot>(&bytes) {
                if best.as_ref().map_or(true, |b| snap.seq > b.seq) {
                    best = Some(snap);
                }
            }
        }
        Ok(best)
    }
}
