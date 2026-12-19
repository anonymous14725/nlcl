use std::path::{Path, PathBuf};
use std::sync::Arc;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;
use tracing::info;
use uuid::Uuid;
use crate::error::{NlclError, Result};

/// Append-only, content-addressed stream. Each entry is a JSON record.
#[derive(Debug, Clone)]
pub struct StreamEntry {
    pub seq: u64,
    pub content_hash: [u8; 32],
    pub payload: Vec<u8>,
}

#[derive(Debug)]
pub struct Stream {
    agent_id: Uuid,
    tenant_id: String,
    path: PathBuf,
    seq: RwLock<u64>,
    file: RwLock<tokio::fs::File>,
}

impl Stream {
    pub async fn open(agent_id: Uuid, tenant_id: String, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path)
            .await?;
        // Count existing lines to derive seq
        let content = tokio::fs::read(&path).await.unwrap_or_default();
        let existing = String::from_utf8_lossy(&content).lines().count() as u64;
        Ok(Self {
            agent_id,
            tenant_id,
            path,
            seq: RwLock::new(existing),
            file: RwLock::new(file),
        })
    }

    pub async fn append(&self, payload: Vec<u8>) -> Result<StreamEntry> {
        let mut hasher = Sha256::new();
        hasher.update(&payload);
        let hash: [u8; 32] = hasher.finalize().into();
        let mut seq_guard = self.seq.write().await;
        let seq = *seq_guard;
        let record = serde_json::json!({
            "seq": seq,
            "agent_id": self.agent_id,
            "tenant_id": self.tenant_id,
            "content_hash": hex::encode(hash),
            "payload": B64.encode(&payload),
            "ts": chrono::Utc::now().to_rfc3339(),
        });
        let line = format!("{}\n", serde_json::to_string(&record)?);
        let mut file = self.file.write().await;
        file.write_all(line.as_bytes()).await?;
        file.flush().await?;
        *seq_guard += 1;
        info!(agent = %self.agent_id, seq, "state appended");
        Ok(StreamEntry { seq, content_hash: hash, payload })
    }

    pub async fn read_all(&self) -> Result<Vec<StreamEntry>> {
        let content = tokio::fs::read(&self.path).await?;
        let mut out = Vec::new();
        for line in String::from_utf8_lossy(&content).lines() {
            if line.trim().is_empty() { continue; }
            let v: serde_json::Value = serde_json::from_str(line)?;
            let seq = v["seq"].as_u64().unwrap_or(0);
            let payload = B64.decode(v["payload"].as_str().unwrap_or(""))
                .map_err(|e| NlclError::StateStore(format!("bad base64 payload: {e}")))?;
            let mut hasher = Sha256::new();
            hasher.update(&payload);
            let hash: [u8; 32] = hasher.finalize().into();
            let stored = v["content_hash"].as_str().unwrap_or("");
            if hex::encode(hash) != stored {
                return Err(NlclError::StateStore(format!(
                    "corruption detected at seq {seq}: content hash mismatch (stored {stored})"
                )));
            }
            out.push(StreamEntry { seq, content_hash: hash, payload });
        }
        Ok(out)
    }
}

/// Top-level state store. Holds all streams, keyed by agent_id.
pub struct StateStore {
    streams: dashmap::DashMap<Uuid, Arc<Stream>>,
    base_dir: PathBuf,
}

impl StateStore {
    pub fn new(base_dir: impl AsRef<Path>) -> Self {
        Self {
            streams: dashmap::DashMap::new(),
            base_dir: base_dir.as_ref().to_path_buf(),
        }
    }

    pub async fn open_stream(&self, agent_id: Uuid, tenant_id: String) -> Result<Arc<Stream>> {
        if let Some(s) = self.streams.get(&agent_id) {
            return Ok(s.clone());
        }
        let path = self.base_dir.join(&tenant_id).join(format!("{agent_id}.jsonl"));
        let s = Arc::new(Stream::open(agent_id, tenant_id, path).await?);
        self.streams.insert(agent_id, s.clone());
        Ok(s)
    }

    pub fn close_stream(&self, agent_id: &Uuid) {
        self.streams.remove(agent_id);
    }

    pub fn open_streams(&self) -> Vec<Uuid> {
        self.streams.iter().map(|s| *s.key()).collect()
    }
}
