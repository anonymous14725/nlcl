use std::path::PathBuf;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaserCheckpoint {
    pub agent_id: Uuid,
    pub seq: u64,
    pub state_blob: Vec<u8>,
    pub created_at: String,
}

pub struct RaserRuntime {
    checkpoint_dir: PathBuf,
    checkpoint_interval_secs: u64,
}

impl RaserRuntime {
    pub fn new(checkpoint_dir: impl Into<PathBuf>, interval_secs: u64) -> Self {
        Self { checkpoint_dir: checkpoint_dir.into(), checkpoint_interval_secs: interval_secs }
    }

    pub fn interval_secs(&self) -> u64 {
        self.checkpoint_interval_secs
    }

    pub async fn save(&self, cp: &RaserCheckpoint) -> Result<PathBuf> {
        tokio::fs::create_dir_all(&self.checkpoint_dir).await?;
        let path = self.checkpoint_dir.join(format!("{}-{}.ckpt", cp.agent_id, cp.seq));
        let tmp = path.with_extension("tmp");
        let bytes = bincode::serialize(cp)
            .map_err(|e| NlclError::Scheduler(format!("serialize: {e}")))?;
        tokio::fs::write(&tmp, bytes).await?;
        tokio::fs::rename(&tmp, &path).await?;
        Ok(path)
    }

    pub async fn load_latest(&self, agent_id: &Uuid) -> Result<Option<RaserCheckpoint>> {
        let mut entries = match tokio::fs::read_dir(&self.checkpoint_dir).await {
            Ok(e) => e,
            Err(_) => return Ok(None),
        };
        let mut best: Option<(u64, PathBuf)> = None;
        while let Some(entry) = entries.next_entry().await? {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.starts_with(&format!("{agent_id}-")) || !name.ends_with(".ckpt") { continue; }
            let seq: u64 = name
                .trim_start_matches(&format!("{agent_id}-"))
                .trim_end_matches(".ckpt")
                .parse().unwrap_or(0);
            if best.as_ref().map_or(true, |(b, _)| seq > *b) {
                best = Some((seq, entry.path()));
            }
        }
        if let Some((_, path)) = best {
            let bytes = tokio::fs::read(path).await?;
            let cp: RaserCheckpoint = bincode::deserialize(&bytes)
                .map_err(|e| NlclError::Scheduler(format!("deserialize: {e}")))?;
            Ok(Some(cp))
        } else {
            Ok(None)
        }
    }
}
