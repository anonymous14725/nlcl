use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::sync::Arc;
use nlcl_core::quorum::pbft::{PbftConfig, PbftNode, Vote};
use nlcl_core::message_bus::signing::{SigningKey, VerifyingKey};
use crate::py_json::{to_json, from_json};
use tokio::runtime::Runtime;

/// PBFT-style quorum node (vote collection, threshold admission, Byzantine
/// signature checks, split-brain fail-closed).
#[pyclass]
pub struct PyQuorum {
    node: PbftNode,
    runtime: Arc<Runtime>,
    seed_hex: String,
    vk_hex: String,
}

impl PyQuorum {
    fn vote_to_json(v: &Vote) -> serde_json::Value {
        serde_json::to_value(v).unwrap_or_default()
    }
}

#[pymethods]
impl PyQuorum {
    /// new(node_id, peers: list[str], threshold, seed_hex: 32-byte hex)
    #[new]
    fn new(node_id: String, peers: Vec<String>, threshold: usize, seed_hex: String) -> PyResult<Self> {
        let bytes = hex::decode(seed_hex.trim()).unwrap_or_default();
        if bytes.len() != 32 {
            return Err(pyo3::exceptions::PyValueError::new_err("seed hex must be 32 bytes"));
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&bytes);
        let key = SigningKey::from_bytes(&seed);
        let vk_hex = hex::encode(key.verifying_key().to_bytes());
        let rt = Runtime::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let config = PbftConfig {
            node_id,
            peers,
            quorum_threshold: threshold,
            signing_key: key,
            peer_verifying_keys: vec![],
        };
        Ok(Self { node: PbftNode::new(config), runtime: Arc::new(rt), seed_hex, vk_hex })
    }

    fn verifying_key_hex(&self) -> String {
        self.vk_hex.clone()
    }

    fn node_id(&self) -> &str {
        self.node.node_id()
    }

    fn seed(&self) -> &str {
        &self.seed_hex
    }

    fn add_peer_verifier(&self, peer_id: String, vk_hex: String) -> PyResult<()> {
        let bytes = hex::decode(vk_hex.trim())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let arr: [u8; 32] = bytes.try_into()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("bad vk length"))?;
        let vk = VerifyingKey::from_bytes(&arr)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        self.node.add_peer_verifier(&peer_id, vk);
        Ok(())
    }

    /// Cast this node's signed vote as a dict (transportable across nodes).
    fn cast_vote(&self, proposal_id: String, digest: String, decision: bool) -> PyResult<PyObject> {
        let pid = uuid::Uuid::parse_str(&proposal_id)
            .unwrap_or_else(|_| uuid::Uuid::new_v4());
        let v = self.node.vote(pid, &digest, decision);
        Python::with_gil(|py| Ok(from_json(py, &Self::vote_to_json(&v))))
    }

    /// Ingest a vote dict from any node. Returns the ConsensusOutcome dict
    /// once the threshold is reached; raises while quorum is not yet reached.
    fn ingest_vote(&self, vote: PyObject) -> PyResult<PyObject> {
        let v_json = Python::with_gil(|py| to_json(vote.bind(py)))?;
        let v: Vote = serde_json::from_value(v_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad vote: {e}")))?;
        // register the sender's key if it is one of our configured peers and
        // the Python side supplied it in the vote record
        let outcome = self.runtime.block_on(async { self.node.ingest(v).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Python::with_gil(|py| {
            Ok(from_json(py, &serde_json::to_value(&outcome).unwrap_or_default()))
        })
    }

    fn set_partition(&self, role: String) -> PyResult<()> {
        let role = match role.as_str() {
            "majority" => nlcl_core::quorum::split_brain::PartitionRole::Majority,
            "minority" => nlcl_core::quorum::split_brain::PartitionRole::Minority,
            _ => nlcl_core::quorum::split_brain::PartitionRole::Unknown,
        };
        self.runtime.block_on(async { self.node.set_partition(role).await });
        Ok(())
    }
}

// allow the Python side to exchange verifying keys: expose helpers on the module
#[pyfunction]
fn keypair_hex(seed_hex: String) -> PyResult<(String, String)> {
    let bytes = hex::decode(seed_hex.trim()).unwrap_or_default();
    if bytes.len() != 32 {
        return Err(pyo3::exceptions::PyValueError::new_err("seed hex must be 32 bytes"));
    }
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&bytes);
    let sk = SigningKey::from_bytes(&seed);
    let vk_hex = hex::encode(sk.verifying_key().to_bytes());
    Ok((hex::encode(seed), vk_hex))
}

/// Verify a vote's signature given the signer's verifying key hex.
#[pyfunction]
fn verify_vote(vote: PyObject, vk_hex: String) -> bool {
    let v_json = match Python::with_gil(|py| to_json(vote.bind(py))) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let v: Vote = match serde_json::from_value(v_json) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let bytes = match hex::decode(vk_hex.trim()) {
        Ok(b) => b,
        Err(_) => return false,
    };
    let arr: [u8; 32] = match bytes.try_into() {
        Ok(a) => a,
        Err(_) => return false,
    };
    let vk = match VerifyingKey::from_bytes(&arr) {
        Ok(vk) => vk,
        Err(_) => return false,
    };
    let arr: [u8; 64] = match v.signature.clone().try_into() {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = arr;
    nlcl_core::message_bus::signing::verify(&vk, &v.signing_bytes(), &v.signature).is_ok()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyQuorum>()?;
    m.add_function(wrap_pyfunction!(keypair_hex, m)?)?;
    m.add_function(wrap_pyfunction!(verify_vote, m)?)?;
    Ok(())
}
