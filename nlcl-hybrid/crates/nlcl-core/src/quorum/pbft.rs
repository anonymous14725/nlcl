use std::sync::Arc;
use dashmap::DashMap;
use ed25519_dalek::{Signer, Verifier};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use uuid::Uuid;
use crate::error::{NlclError, Result};
use crate::message_bus::signing::{SigningKey, VerifyingKey};
use super::split_brain::{PartitionRole, PartitionState};

#[derive(Debug, Clone)]
pub struct PbftConfig {
    pub node_id: String,
    pub peers: Vec<String>,       // peer node IDs (does not include self)
    pub quorum_threshold: usize,  // e.g., 2 for 3-node cluster
    pub signing_key: SigningKey,
    pub peer_verifying_keys: Vec<(String, VerifyingKey)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vote {
    pub proposal_id: Uuid,
    pub node_id: String,
    pub decision: bool,
    pub digest: String,
    pub signature: Vec<u8>,
}

impl Vote {
    pub fn signing_bytes(&self) -> Vec<u8> {
        format!("{}|{}|{}|{}", self.proposal_id, self.node_id, self.decision, self.digest).into_bytes()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsensusOutcome {
    pub proposal_id: Uuid,
    pub admitted: bool,
    pub yes_votes: usize,
    pub no_votes: usize,
    pub threshold: usize,
    pub signers: Vec<String>,
}

pub struct PbftNode {
    config: PbftConfig,
    peer_verifiers: DashMap<String, VerifyingKey>,
    pending_votes: DashMap<Uuid, Vec<Vote>>,
    partition: Arc<RwLock<PartitionState>>,
}

impl PbftNode {
    pub fn new(config: PbftConfig) -> Self {
        let peer_vks = config.peer_verifying_keys.clone();
        let peer_verifiers = DashMap::new();
        for (id, vk) in peer_vks {
            peer_verifiers.insert(id, vk);
        }
        Self {
            config,
            peer_verifiers,
            pending_votes: DashMap::new(),
            partition: Arc::new(RwLock::new(PartitionState::default())),
        }
    }

    pub fn node_id(&self) -> &str {
        &self.config.node_id
    }

    /// Register (or replace) a peer's verifying key for signature checks.
    pub fn add_peer_verifier(&self, peer_id: &str, vk: VerifyingKey) {
        self.peer_verifiers.insert(peer_id.to_string(), vk);
    }

    pub fn peer_ids(&self) -> Vec<String> {
        self.peer_verifiers.iter().map(|r| r.key().clone()).collect()
    }

    pub fn vote(&self, proposal_id: Uuid, digest: &str, decision: bool) -> Vote {
        let mut v = Vote {
            proposal_id,
            node_id: self.config.node_id.clone(),
            decision,
            digest: digest.to_string(),
            signature: vec![],
        };
        v.signature = self.config.signing_key.sign(&v.signing_bytes()).to_bytes().to_vec();
        v
    }

    pub async fn ingest(&self, vote: Vote) -> Result<ConsensusOutcome> {
        // Verify signature
        if vote.node_id != self.config.node_id {
            let vk = self.peer_verifiers.get(&vote.node_id)
                .map(|v| *v)
                .ok_or_else(|| NlclError::Quorum(format!("unknown voter {}", vote.node_id)))?;
            let sig_bytes: [u8; 64] = vote.signature.clone().try_into()
                .map_err(|_| NlclError::SignatureInvalid)?;
            vk.verify(&vote.signing_bytes(), &ed25519_dalek::Signature::from_bytes(&sig_bytes))
                .map_err(|_| NlclError::SignatureInvalid)?;
        } else {
            // self-votes are signed with our own key; verify with it too
            let sig_bytes: [u8; 64] = vote.signature.clone().try_into()
                .map_err(|_| NlclError::SignatureInvalid)?;
            self.config.signing_key.verifying_key()
                .verify(&vote.signing_bytes(), &ed25519_dalek::Signature::from_bytes(&sig_bytes))
                .map_err(|_| NlclError::SignatureInvalid)?;
        }
        // Split-brain check
        let partition = self.partition.read().await;
        if partition.role == PartitionRole::Minority {
            return Err(NlclError::Quorum("minority partition cannot admit".into()));
        }
        drop(partition);
        let mut entry = self.pending_votes.entry(vote.proposal_id).or_default();
        entry.push(vote.clone());
        let yes = entry.iter().filter(|v| v.decision).count();
        let no = entry.iter().filter(|v| !v.decision).count();
        let needed = self.config.quorum_threshold;
        let admitted = yes >= needed;
        let rejected = no >= needed;
        if admitted || rejected {
            let outcome = ConsensusOutcome {
                proposal_id: vote.proposal_id,
                admitted,
                yes_votes: yes,
                no_votes: no,
                threshold: needed,
                signers: entry.iter().map(|v| v.node_id.clone()).collect(),
            };
            drop(entry);
            self.pending_votes.remove(&vote.proposal_id);
            // In real PBFT, this would also trigger the commit phase; for now we return the outcome.
            Ok(outcome)
        } else {
            Err(NlclError::Quorum(format!("quorum not reached yet ({}/{})", yes, needed)))
        }
    }

    pub async fn set_partition(&self, role: PartitionRole) {
        let mut p = self.partition.write().await;
        *p = PartitionState { role, updated_at: chrono::Utc::now().to_rfc3339() };
    }
}
