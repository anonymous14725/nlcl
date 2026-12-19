use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use std::sync::Arc;
use nlcl_core::audit_chain::verify::{AuditChain, AuditChainConfig};
use nlcl_core::audit_chain::leaf::AuditLeaf;
use nlcl_core::audit_chain::merkle::MerkleProof;
use nlcl_core::message_bus::signing;
use crate::py_json::{to_json, from_json};

/// The audit chain lives in Rust: append-only, Ed25519-signed, Merkle-rooted.
/// `open(path, seed_hex)` — seed_hex is 32 bytes (hex) for a deterministic key.
#[pyclass]
pub struct PyAuditChain {
    chain: AuditChain,
    seed_hex: String,
    runtime: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl PyAuditChain {
    #[staticmethod]
    fn open(path: String, seed_hex: String) -> PyResult<Self> {
        let bytes = hex::decode(seed_hex.trim()).unwrap_or_default();
        let (sk, seed) = if bytes.len() == 32 {
            let mut s = [0u8; 32];
            s.copy_from_slice(&bytes);
            (signing::SigningKey::from_bytes(&s), seed_hex)
        } else {
            // generate a fresh key and report its seed so Python can persist it
            let sk = signing::generate_signing_key();
            let mut s = [0u8; 32];
            s.copy_from_slice(sk.as_bytes());
            (sk, hex::encode(s))
        };
        let vk = sk.verifying_key();
        let cfg = AuditChainConfig {
            path: path.into(),
            signing_key: sk,
            verifying_key: vk,
        };
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let chain = rt.block_on(async { AuditChain::open(cfg).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("audit chain open failed: {e}")))?;
        Ok(Self { chain, seed_hex: seed, runtime: Arc::new(rt) })
    }

    fn seed_hex(&self) -> &str {
        &self.seed_hex
    }

    /// Append a leaf (dict with AuditLeaf fields; missing fields take defaults);
    /// leaf hash is computed and signed here.
    fn append(&self, leaf: &Bound<'_, PyDict>) -> PyResult<PyObject> {
        let value = to_json(leaf)?;
        // merge the caller's fields over a default leaf so partial dicts work
        let mut base = serde_json::to_value(AuditLeaf::default())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if let (Some(u), Some(b)) = (value.as_object(), base.as_object_mut()) {
            for (k, v) in u {
                b.insert(k.clone(), v.clone());
            }
        }
        let mut l: AuditLeaf = serde_json::from_value(base)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad leaf: {e}")))?;
        let out = self.runtime.block_on(async { self.chain.append(l).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        l = out;
        Python::with_gil(|py| {
            Ok(from_json(py, &serde_json::to_value(&l).unwrap_or_default()))
        })
    }

    fn replay(&self) -> bool {
        self.runtime.block_on(async { self.chain.replay().await }).is_ok()
    }

    fn replay_error(&self) -> Option<String> {
        match self.runtime.block_on(async { self.chain.replay().await }) {
            Ok(_) => None,
            Err(e) => Some(e.to_string()),
        }
    }

    fn len(&self) -> usize {
        self.runtime.block_on(async { self.chain.len().await })
    }

    fn has_admission(&self, candidate_digest: String) -> bool {
        self.runtime.block_on(async { self.chain.has_admission(&candidate_digest).await })
    }

    fn merkle_root(&self) -> String {
        hex::encode(self.runtime.block_on(async { self.chain.root().await }))
    }

    fn prove(&self, leaf_hash: String) -> Option<PyObject> {
        let proof = self.runtime.block_on(async { self.chain.prove(&leaf_hash).await })?;
        Python::with_gil(|py| {
            Some(from_json(py, &serde_json::to_value(&proof).unwrap_or_default()))
        })
    }

    fn verify_proof(&self, leaf_hash: String, proof: PyObject) -> bool {
        let proof_json = Python::with_gil(|py| {
            crate::py_json::to_json(proof.bind(py))
        });
        let proof: MerkleProof = match proof_json.and_then(|v| serde_json::from_value(v).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))) {
            Ok(p) => p,
            Err(_) => return false,
        };
        self.runtime.block_on(async { self.chain.verify_proof(&leaf_hash, &proof).await })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAuditChain>()?;
    Ok(())
}
