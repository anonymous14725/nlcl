use std::path::PathBuf;
use std::sync::Arc;
use blake3::Hasher;
use ed25519_dalek::{Signer, Verifier};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;
use tracing::info;
use serde::{Deserialize, Serialize};
use crate::error::{NlclError, Result};
use super::leaf::{AuditLeaf, AdmissionVerdict};
use super::merkle::{MerkleTree, MerkleProof, verify_proof};
use crate::message_bus::signing::{SigningKey, VerifyingKey};

#[derive(Debug, Clone)]
pub struct AuditChainConfig {
    pub path: PathBuf,
    pub signing_key: SigningKey,
    pub verifying_key: VerifyingKey,
}

/// One persisted JSONL line: the leaf plus the Ed25519 signature over the leaf
/// hash.  (The blueprint signed the hash but never persisted the signature; a
/// signature that is not stored cannot be re-verified after a restart, so the
/// record wraps the leaf with its signature.)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditRecord {
    pub leaf: AuditLeaf,
    pub signature: String, // hex(ed25519(leaf_hash))
}

pub struct AuditChain {
    config: AuditChainConfig,
    leaves: Arc<Mutex<Vec<AuditLeaf>>>,
    signer_id: String,
}

impl AuditChain {
    pub async fn open(config: AuditChainConfig) -> Result<Self> {
        let records = Self::load(&config.path).await?;
        let mut leaves = Vec::with_capacity(records.len());
        for rec in records {
            // re-verify the stored signature over the leaf hash (signed over the
            // hex string, exactly as append() signed it)
            let sig_bytes = hex::decode(&rec.signature).unwrap_or_default();
            let sig = ed25519_dalek::Signature::from_slice(&sig_bytes)
                .map_err(|_| NlclError::SignatureInvalid)?;
            config
                .verifying_key
                .verify(rec.leaf.leaf_hash.as_bytes(), &sig)
                .map_err(|_| NlclError::AuditChain(format!("signature invalid for leaf {}", &rec.leaf.leaf_hash[..16.min(rec.leaf.leaf_hash.len())])))?;
            leaves.push(rec.leaf);
        }
        Ok(Self {
            config,
            leaves: Arc::new(Mutex::new(leaves)),
            signer_id: "audit_chain".into(),
        })
    }

    async fn load(path: &PathBuf) -> Result<Vec<AuditRecord>> {
        let bytes = match tokio::fs::read(path).await {
            Ok(b) => b,
            Err(_) => return Ok(Vec::new()),
        };
        let mut out = Vec::new();
        for line in String::from_utf8_lossy(&bytes).lines() {
            if line.trim().is_empty() { continue; }
            let rec: AuditRecord = serde_json::from_str(line)?;
            out.push(rec);
        }
        Ok(out)
    }

    pub async fn append(&self, mut leaf: AuditLeaf) -> Result<AuditLeaf> {
        let mut guard = self.leaves.lock().await;
        let prev = guard.last().map(|l| l.leaf_hash.clone()).unwrap_or_else(|| "genesis".into());
        leaf.previous_leaf_hash = prev.clone();
        leaf.leaf_hash = String::new(); // the hash covers the body with an empty hash field
        let mut hasher = Hasher::new();
        hasher.update(prev.as_bytes());
        hasher.update(&serde_json::to_vec(&leaf)?);
        let leaf_hash = hex::encode(hasher.finalize().as_bytes());
        leaf.leaf_hash = leaf_hash.clone();
        // Sign the leaf hash
        let sig = self.config.signing_key.sign(leaf_hash.as_bytes()).to_bytes().to_vec();
        // Append to chain
        guard.push(leaf.clone());
        // Persist line
        if let Some(parent) = self.config.path.parent() {
            tokio::fs::create_dir_all(parent).await.ok();
        }
        let rec = AuditRecord { leaf: leaf.clone(), signature: hex::encode(sig) };
        let line = serde_json::to_string(&rec)? + "\n";
        let mut f = tokio::fs::OpenOptions::new()
            .create(true).append(true).open(&self.config.path).await?;
        f.write_all(line.as_bytes()).await?;
        f.flush().await?;
        let _ = &self.signer_id;
        info!(leaf_hash = %leaf_hash, "audit leaf appended");
        Ok(leaf)
    }

    pub async fn len(&self) -> usize {
        self.leaves.lock().await.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.leaves.lock().await.is_empty()
    }

    /// Digests of admitted candidates (used by the lifecycle manager to check
    /// admission tokens before spawning an agent).
    pub async fn has_admission(&self, candidate_digest: &str) -> bool {
        let guard = self.leaves.lock().await;
        guard.iter().any(|l| l.candidate_digest == candidate_digest && l.verdict == AdmissionVerdict::Admitted)
    }

    pub async fn root(&self) -> [u8; 32] {
        let guard = self.leaves.lock().await;
        let hashes: Vec<[u8; 32]> = guard.iter().map(leaf_hash_arr).collect();
        MerkleTree::build(hashes).root
    }

    pub async fn prove(&self, leaf_hash: &str) -> Option<MerkleProof> {
        let guard = self.leaves.lock().await;
        let hashes: Vec<[u8; 32]> = guard.iter().map(leaf_hash_arr).collect();
        let idx = guard.iter().position(|l| l.leaf_hash == leaf_hash)?;
        MerkleTree::build(hashes).proof(idx)
    }

    pub async fn verify_proof(&self, leaf_hash: &str, proof: &MerkleProof) -> bool {
        let arr = match hex::decode(leaf_hash) {
            Ok(b) => {
                let mut a = [0u8; 32];
                let n = b.len().min(32);
                a[..n].copy_from_slice(&b[..n]);
                a
            }
            Err(_) => return false,
        };
        verify_proof(arr, proof)
    }

    pub async fn replay(&self) -> Result<usize> {
        let guard = self.leaves.lock().await;
        let mut prev = "genesis".to_string();
        for leaf in guard.iter() {
            if leaf.previous_leaf_hash != prev {
                return Err(NlclError::AuditChain(format!(
                    "chain broken at leaf {}: previous {} != expected {}",
                    leaf.leaf_hash, leaf.previous_leaf_hash, prev
                )));
            }
            // each leaf must also hash to its claimed leaf_hash
            let mut hasher = Hasher::new();
            hasher.update(leaf.previous_leaf_hash.as_bytes());
            let mut l2 = leaf.clone();
            l2.leaf_hash = String::new();
            hasher.update(&serde_json::to_vec(&l2)?);
            if hex::encode(hasher.finalize().as_bytes()) != leaf.leaf_hash {
                return Err(NlclError::AuditChain(format!("leaf hash mismatch at {}", leaf.leaf_hash)));
            }
            prev = leaf.leaf_hash.clone();
        }
        Ok(guard.len())
    }
}

fn leaf_hash_arr(l: &AuditLeaf) -> [u8; 32] {
    let bytes = hex::decode(&l.leaf_hash).unwrap_or_default();
    let mut arr = [0u8; 32];
    let n = bytes.len().min(32);
    arr[..n].copy_from_slice(&bytes[..n]);
    arr
}

/// Rebuild state from audit chain alone (cold-start).
pub async fn cold_start_replay(chain: &AuditChain, reconstruct: impl Fn(&AuditLeaf) -> Result<()>) -> Result<usize> {
    let guard = chain.leaves.lock().await;
    let mut count = 0;
    for leaf in guard.iter() {
        if leaf.verdict == AdmissionVerdict::Admitted {
            reconstruct(leaf)?;
            count += 1;
        }
    }
    Ok(count)
}
