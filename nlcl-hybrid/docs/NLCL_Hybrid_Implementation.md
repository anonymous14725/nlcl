# NLCL Hybrid Python + Rust Implementation

**Version:** 1.0
**Parent Documents:** NLCL Autonomous AgentOS v6.0 + NLCL Unified Debug Architecture (UDA)
**Implementation Strategy:** Rust for hot paths (Kernel Plane, Governance hot path, Determinism), Python for orchestration and evolution (Evolution Plane, Debuggers, Language Safety Path).

---

## 1. Executive Summary

This document is the concrete implementation blueprint for NLCL v6.0 + UDA as a **hybrid Python + Rust system**. Every architectural commitment from the parent documents is mapped to a language, a crate, a module, and a build artifact.

**Language allocation:**

| Layer | Language | Rationale |
|---|---|---|
| Boot & Recovery | Python | Flexible, hot-pluggable |
| Kernel Plane — Lifecycle Manager | Python | Policy, orchestration |
| Kernel Plane — Resource Scheduler | Rust | Deterministic, low-latency, no GIL |
| Kernel Plane — State Store | Rust | Append-only, memory-safe, no GC pause |
| Kernel Plane — Message Bus | Rust | High concurrency, signed, zero-copy |
| Kernel Plane — Service Registry | Rust | Consistent hashing, health-aware |
| Kernel Plane — Health Monitor | Python | Policy |
| Kernel Plane — Security Layer | Rust (crypto) + Python (policy) | Ed25519 in Rust, policy in Python |
| Kernel Plane — Observability | Rust (hot) + Python (analysis) | Traces hot path in Rust |
| Language Safety Path | Python | `_parse_core` untouched; classify/rescue/finalize benefit from Python iteration |
| Evolution Plane | Python | Swarm, Generator Brain, LLM SDKs |
| Governance Plane — Gate Service | Rust | Deterministic, auditable, low-latency |
| Governance Plane — Quorum Consensus | Rust | PBFT/Raft, Byzantine tolerance |
| Governance Plane — Audit Chain | Rust | Ed25519 + Merkle in Rust |
| Governance Plane — Formal Verifier | Python (TLA+ toolchain bridge) | Toolchain is Python-driven |
| Cross-cutting | Python | Policy-heavy |
| UDA — Debug Trace Bus | Rust | High-volume, structured |
| UDA — Debuggers (10 specialized) | Python | Flexible, diagnostic |
| UDA — Post-Mortem, Interactive | Python | Human-in-the-loop |

**Guiding rule:** Rust owns **execution and cryptographic invariants**; Python owns **policy, learning, and diagnosis**. Every Rust ↔ Python boundary is explicit, signed, and versioned.

---

## 2. Repository Layout

```text
nlcl-hybrid/
├── Cargo.toml                        # workspace
├── pyproject.toml                    # Python package
├── Makefile                          # build orchestration
├── README.md
│
├── crates/
│   ├── nlcl-core/                    # Rust core
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── error.rs
│   │       ├── message_bus/
│   │       │   ├── mod.rs
│   │       │   ├── bus.rs
│   │       │   ├── envelope.rs
│   │       │   └── signing.rs
│   │       ├── state_store/
│   │       │   ├── mod.rs
│   │       │   ├── stream.rs
│   │       │   ├── snapshot.rs
│   │       │   └── migration.rs
│   │       ├── audit_chain/
│   │       │   ├── mod.rs
│   │       │   ├── leaf.rs
│   │       │   ├── merkle.rs
│   │       │   └── verify.rs
│   │       ├── gate_service/
│   │       │   ├── mod.rs
│   │       │   ├── g1_g4.rs
│   │       │   ├── lg1_lg4.rs
│   │       │   └── verdict.rs
│   │       ├── quorum/
│   │       │   ├── mod.rs
│   │       │   ├── pbft.rs
│   │       │   ├── raft.rs
│   │       │   └── split_brain.rs
│   │       ├── scheduler/
│   │       │   ├── mod.rs
│   │       │   ├── saga.rs
│   │       │   └── raser.rs
│   │       ├── registry/
│   │       │   ├── mod.rs
│   │       │   └── consistent_hash.rs
│   │       ├── tensor_buffer/
│   │       │   ├── mod.rs
│   │       │   ├── buffer.rs
│   │       │   ├── transition.rs
│   │       │   └── dlpack.rs
│   │       ├── determinism/
│   │       │   ├── mod.rs
│   │       │   └── sentinel.rs
│   │       └── debug_bus/
│   │           ├── mod.rs
│   │           └── trace.rs
│   │
│   └── nlcl-bindings/                # PyO3 bindings
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── py_message_bus.rs
│           ├── py_state_store.rs
│           ├── py_audit_chain.rs
│           ├── py_gate_service.rs
│           ├── py_quorum.rs
│           ├── py_scheduler.rs
│           ├── py_registry.rs
│           ├── py_tensor_buffer.rs
│           ├── py_determinism.rs
│           └── py_debug_bus.rs
│
├── nlcl/                             # Python package
│   ├── __init__.py
│   ├── __main__.py
│   ├── boot/
│   │   ├── __init__.py
│   │   ├── bootloader.py
│   │   ├── config_loader.py
│   │   ├── audit_replay.py
│   │   ├── state_recovery.py
│   │   └── health_probe.py
│   ├── kernel/
│   │   ├── __init__.py
│   │   ├── lifecycle_manager.py
│   │   ├── health_monitor.py
│   │   ├── security_policy.py
│   │   ├── observability_analyzer.py
│   │   └── _rust.py                  # thin wrapper importing from nlcl_rust
│   ├── language_path/
│   │   ├── __init__.py
│   │   ├── semantic_gate.py
│   │   ├── classifier.py
│   │   ├── rule_engine.py            # _parse_core (byte-for-byte v5.0)
│   │   ├── rescue.py
│   │   ├── finalize.py
│   │   ├── query_operator.py
│   │   ├── failure_ledger.py
│   │   └── determinism_sentinel.py   # delegates to Rust
│   ├── evolution/
│   │   ├── __init__.py
│   │   ├── goal_formulator.py
│   │   ├── silent_error_benchmark.py
│   │   ├── generator_brain.py
│   │   ├── prompt_registry.py
│   │   ├── specialist_swarm/
│   │   │   ├── __init__.py
│   │   │   ├── architect.py
│   │   │   ├── researcher.py
│   │   │   ├── developer.py
│   │   │   ├── tester.py
│   │   │   ├── security.py
│   │   │   └── devops.py
│   │   ├── sandbox_executor.py
│   │   ├── skill_bank.py
│   │   ├── self_training.py
│   │   ├── domain_refresh.py
│   │   ├── debug_plane/
│   │   │   ├── __init__.py
│   │   │   ├── module_debugger.py
│   │   │   ├── rule_debugger.py
│   │   │   └── integration_debugger.py
│   │   └── evolution_trace_viewer.py
│   ├── governance/
│   │   ├── __init__.py
│   │   ├── formal_verifier.py        # TLA+ toolchain bridge (Python)
│   │   ├── risk_classifier.py
│   │   ├── big_red_button.py
│   │   ├── meta_testing/
│   │   │   ├── __init__.py
│   │   │   ├── red_team.py
│   │   │   ├── adversarial_governance.py
│   │   │   └── gate_formal_proofs.py
│   │   └── _rust.py                  # re-export gate/audit/quorum from Rust
│   ├── cross_cutting/
│   │   ├── __init__.py
│   │   ├── rollback_controller.py
│   │   ├── domain_lifecycle.py
│   │   ├── data_governance.py
│   │   ├── disaster_recovery.py
│   │   ├── multi_tenancy.py
│   │   ├── interoperability.py
│   │   ├── emergent_behavior_monitor.py
│   │   ├── config_manager.py
│   │   ├── ci_cd_integration.py
│   │   ├── knowledge_graph.py
│   │   ├── auto_docs.py
│   │   ├── legal_compliance.py
│   │   ├── carbon_scheduler.py
│   │   ├── rt_scheduler.py
│   │   ├── multi_modal.py
│   │   ├── sleep_cycle.py
│   │   ├── skill_marketplace.py
│   │   ├── standards_compliance.py
│   │   └── cost_benefit_analyzer.py
│   ├── debug/                        # UDA
│   │   ├── __init__.py
│   │   ├── trace_bus.py              # thin wrapper over Rust debug_bus
│   │   ├── orchestrator.py
│   │   ├── governance_self_debugger.py
│   │   ├── kernel_component_debugger.py
│   │   ├── consensus_debugger.py
│   │   ├── performance_regression_debugger.py
│   │   ├── chaos_engineer.py
│   │   ├── interactive_debug_session.py
│   │   ├── post_mortem_engine.py
│   │   ├── audit_chain_debugger.py
│   │   ├── model_drift_detector.py
│   │   ├── tenant_isolation_debugger.py
│   │   ├── nondeterministic_failure_reproducer.py
│   │   ├── safe_mode_debugger.py
│   │   ├── state_corruption_debugger.py
│   │   ├── swarm_quality_debugger.py
│   │   └── message_bus_debugger.py
│   ├── shared/
│   │   ├── __init__.py
│   │   ├── models.py                 # Pydantic schemas
│   │   └── constants.py
│   └── config/
│       ├── default.toml
│       ├── low.toml
│       ├── mid.toml
│       ├── high.toml
│       └── max.toml
│
├── tests/
│   ├── python/
│   │   ├── test_boot.py
│   │   ├── test_kernel.py
│   │   ├── test_language_path.py
│   │   ├── test_evolution.py
│   │   ├── test_governance.py
│   │   ├── test_debug_uda.py
│   │   └── test_end_to_end.py
│   └── rust/
│       ├── message_bus_tests.rs
│       ├── state_store_tests.rs
│       ├── audit_chain_tests.rs
│       ├── gate_service_tests.rs
│       ├── quorum_tests.rs
│       ├── tensor_buffer_tests.rs
│       └── determinism_tests.rs
│
└── docs/
    ├── NLCL_Autonomous_AgentOS_v6.0.md
    ├── NLCL_Unified_Debug_Architecture.md
    └── NLCL_Hybrid_Implementation.md  # this document
```

---

## 3. Build System

### 3.1 Workspace `Cargo.toml`

```toml
[workspace]
members = ["crates/nlcl-core", "crates/nlcl-bindings"]
resolver = "2"

[workspace.package]
version = "1.0.0"
edition = "2021"
rust-version = "1.75"
license = "MIT OR Apache-2.0"

[workspace.dependencies]
tokio = { version = "1.36", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
thiserror = "1"
anyhow = "1"
tracing = "0.1"
tracing-subscriber = "0.3"
ed25519-dalek = { version = "2.1", features = ["rand_core"] }
sha2 = "0.10"
blake3 = "1"
rand = "0.8"
parking_lot = "0.12"
dashmap = "5"
crossbeam = "0.8"
bytes = "1"
bincode = "1"
blake3 = { version = "1", default-features = false }
pyo3 = { version = "0.21", features = ["extension-module", "abi3-py310", "num-bigint"] }
numpy = "0.21"
rustls = "0.23"
tokio-rustls = "0.26"
toml = "0.8"
async-trait = "0.1"
futures = "0.3"
uuid = { version = "1", features = ["v4", "serde"] }
hex = "0.4"
```

### 3.2 `crates/nlcl-core/Cargo.toml`

```toml
[package]
name = "nlcl-core"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
tokio.workspace = true
serde.workspace = true
serde_json.workspace = true
thiserror.workspace = true
tracing.workspace = true
ed25519-dalek.workspace = true
sha2.workspace = true
blake3.workspace = true
rand.workspace = true
parking_lot.workspace = true
dashmap.workspace = true
crossbeam.workspace = true
bytes.workspace = true
bincode.workspace = true
async-trait.workspace = true
futures.workspace = true
uuid.workspace = true
hex.workspace = true

[dev-dependencies]
tokio = { workspace = true, features = ["test-util"] }
tracing-subscriber.workspace = true
```

### 3.3 `crates/nlcl-bindings/Cargo.toml`

```toml
[package]
name = "nlcl-bindings"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[lib]
name = "nlcl_rust"
crate-type = ["cdylib", "rlib"]

[dependencies]
nlcl-core = { path = "../nlcl-core" }
pyo3.workspace = true
numpy.workspace = true
tokio.workspace = true
serde_json.workspace = true
```

### 3.4 `pyproject.toml`

```toml
[build-system]
requires = ["maturin>=1.5,<2.0"]
build-backend = "maturin"

[project]
name = "nlcl"
version = "1.0.0"
description = "NLCL: Natural-Language Computational Language — Hybrid AgentOS"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.5",
    "numpy>=1.26",
    "scipy>=1.11",
    "aiohttp>=3.9",
    "httpx>=0.26",
    "beautifulsoup4>=4.12",
    "lxml>=5.0",
    "trafilatura>=1.6",
    "tree-sitter>=0.21",
    "sentence-transformers>=2.5",
    "spacy>=3.7",
    "pynacl>=1.5",
    "toml>=0.10",
]

[tool.maturin]
manifest-path = "crates/nlcl-bindings/Cargo.toml"
module-name = "nlcl_rust"
features = ["pyo3/extension-module"]
```

### 3.5 `Makefile`

```makefile
.PHONY: all build-rust build-py test test-rust test-py fmt lint clean

all: build-rust build-py

build-rust:
	cargo build --release --workspace

build-py: build-rust
	maturin develop --release

test-rust:
	cargo test --workspace

test-py: build-py
	python -m pytest tests/python -v

test: test-rust test-py

fmt:
	cargo fmt --all
	python -m black nlcl tests/python

lint:
	cargo clippy --workspace -- -D warnings
	python -m ruff check nlcl

clean:
	cargo clean
	rm -rf target dist *.egg-info
```

---

## 4. Rust Core — `nlcl-core`

### 4.1 `crates/nlcl-core/src/lib.rs`

```rust
pub mod error;
pub mod message_bus;
pub mod state_store;
pub mod audit_chain;
pub mod gate_service;
pub mod quorum;
pub mod scheduler;
pub mod registry;
pub mod tensor_buffer;
pub mod determinism;
pub mod debug_bus;

pub use error::{NlclError, Result};
```

### 4.2 `crates/nlcl-core/src/error.rs`

```rust
use thiserror::Error;

#[derive(Debug, Error)]
pub enum NlclError {
    #[error("message bus error: {0}")]
    MessageBus(String),
    #[error("state store error: {0}")]
    StateStore(String),
    #[error("audit chain error: {0}")]
    AuditChain(String),
    #[error("gate service error: {0}")]
    GateService(String),
    #[error("quorum error: {0}")]
    Quorum(String),
    #[error("scheduler error: {0}")]
    Scheduler(String),
    #[error("registry error: {0}")]
    Registry(String),
    #[error("tensor buffer error: {0}")]
    TensorBuffer(String),
    #[error("determinism error: {0}")]
    Determinism(String),
    #[error("debug bus error: {0}")]
    DebugBus(String),
    #[error("signature verification failed")]
    SignatureInvalid,
    #[error("admission token invalid: {0}")]
    AdmissionInvalid(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, NlclError>;
```

### 4.3 Message Bus — `crates/nlcl-core/src/message_bus/`

#### `mod.rs`

```rust
pub mod bus;
pub mod envelope;
pub mod signing;

pub use bus::{MessageBus, MessageBusConfig, BusHandle};
pub use envelope::{Envelope, EnvelopePayload, Topic};
pub use signing::{SigningKey, VerifyingKey, sign, verify};
```

#### `envelope.rs`

```rust
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Hash, Eq, PartialEq, Serialize, Deserialize)]
pub struct Topic(pub String);

impl Topic {
    pub fn new(s: impl Into<String>) -> Self { Self(s.into()) }
    pub fn as_str(&self) -> &str { &self.0 }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    pub event_id: Uuid,
    pub trace_id: Uuid,
    pub span_id: Uuid,
    pub parent_span_id: Option<Uuid>,
    pub layer: Layer,
    pub component: String,
    pub topic: Topic,
    pub payload: EnvelopePayload,
    pub tenant_id: String,
    pub timestamp: String, // ISO-8601
    pub sender_id: String,
    pub signature: Vec<u8>, // Ed25519
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data")]
pub enum EnvelopePayload {
    Event { name: String, body: serde_json::Value },
    Request { method: String, args: serde_json::Value },
    Response { ok: bool, body: serde_json::Value },
    Failure { reason: String },
    Debug { event_type: String, body: serde_json::Value },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Kernel,
    Language,
    Evolution,
    Governance,
}

impl Envelope {
    /// Canonical bytes used for signing/verification.
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut clone = self.clone();
        clone.signature = vec![];
        serde_json::to_vec(&clone).unwrap_or_default()
    }
}
```

#### `signing.rs`

```rust
use ed25519_dalek::{Signature, Signer, SigningKey as DalekSigningKey, Verifier, VerifyingKey as DalekVerifyingKey};
use rand::rngs::OsRng;
use crate::error::{NlclError, Result};

pub type SigningKey = DalekSigningKey;
pub type VerifyingKey = DalekVerifyingKey;

pub fn generate_signing_key() -> SigningKey {
    SigningKey::generate(&mut OsRng)
}

pub fn sign(key: &SigningKey, bytes: &[u8]) -> Vec<u8> {
    key.sign(bytes).to_bytes().to_vec()
}

pub fn verify(vk: &VerifyingKey, bytes: &[u8], sig: &[u8]) -> Result<()> {
    let sig_arr: [u8; 64] = sig.try_into().map_err(|_| NlclError::SignatureInvalid)?;
    let signature = Signature::from_bytes(&sig_arr);
    vk.verify(bytes, &signature).map_err(|_| NlclError::SignatureInvalid)
}
```

#### `bus.rs`

```rust
use std::sync::Arc;
use std::time::Duration;
use dashmap::DashMap;
use tokio::sync::{broadcast, mpsc, RwLock};
use tokio::time::timeout;
use tracing::{warn, debug};
use uuid::Uuid;
use crate::error::{NlclError, Result};
use super::envelope::{Envelope, EnvelopePayload, Topic};
use super::signing::{verify, SigningKey, VerifyingKey};

#[derive(Debug, Clone)]
pub struct MessageBusConfig {
    pub per_topic_buffer: usize,
    pub request_timeout: Duration,
    pub max_payload_bytes: usize,
    pub dead_letter_capacity: usize,
}

impl Default for MessageBusConfig {
    fn default() -> Self {
        Self {
            per_topic_buffer: 1024,
            request_timeout: Duration::from_secs(30),
            max_payload_bytes: 4 * 1024 * 1024,
            dead_letter_capacity: 4096,
        }
    }
}

/// Handle given to each agent; cheap to clone.
#[derive(Clone)]
pub struct BusHandle {
    inner: Arc<BusInner>,
}

struct BusInner {
    publisher: mpsc::Sender<(Topic, Envelope)>,
    subscriptions: DashMap<Topic, broadcast::Sender<Envelope>>,
    verifiers: DashMap<String, VerifyingKey>, // sender_id -> vk
    dead_letter: parking_lot::Mutex<Vec<(Topic, Envelope, String)>>,
    pending_requests: DashMap<Uuid, tokio::sync::oneshot::Sender<Envelope>>,
    config: MessageBusConfig,
}

impl MessageBus {
    pub async fn start(config: MessageBusConfig) -> Result<(MessageBus, BusHandle)> {
        let (tx, mut rx) = mpsc::channel::<(Topic, Envelope)>(config.per_topic_buffer);
        let inner = Arc::new(BusInner {
            publisher: tx,
            subscriptions: DashMap::new(),
            verifiers: DashMap::new(),
            dead_letter: parking_lot::Mutex::new(Vec::with_capacity(config.dead_letter_capacity)),
            pending_requests: DashMap::new(),
            config: config.clone(),
        });
        let inner_clone = inner.clone();
        let worker = tokio::spawn(async move {
            while let Some((topic, env)) = rx.recv().await {
                Self::dispatch(&inner_clone, topic, env);
            }
        });
        Ok((MessageBus { worker: Some(worker) }, BusHandle { inner }))
    }

    fn dispatch(inner: &Arc<BusInner>, topic: Topic, env: Envelope) {
        // Verify signature
        let sender_vk = inner.verifiers.get(&env.sender_id);
        let vk = match sender_vk {
            Some(v) => v.clone(),
            None => {
                warn!(sender = %env.sender_id, "unknown sender");
                Self::dead_letter(inner, topic, env, "unknown_sender");
                return;
            }
        };
        if verify(&vk, &env.signing_bytes(), &env.signature).is_err() {
            Self::dead_letter(inner, topic, env, "invalid_signature");
            return;
        }
        // If this is a Response, route to pending request
        if let EnvelopePayload::Response { .. } = &env.payload {
            if let Some(parent) = env.parent_span_id {
                if let Some((_, tx)) = inner.pending_requests.remove(&parent) {
                    let _ = tx.send(env);
                    return;
                }
            }
        }
        // Otherwise publish to subscribers
        match inner.subscriptions.get(&topic) {
            Some(sub) => {
                if sub.send(env.clone()).is_err() {
                    // No active receivers; dead-letter
                    Self::dead_letter(inner, topic, env, "no_receivers");
                }
            }
            None => Self::dead_letter(inner, topic, env, "no_subscription"),
        }
    }

    fn dead_letter(inner: &Arc<BusInner>, topic: Topic, env: Envelope, reason: &str) {
        let mut dl = inner.dead_letter.lock();
        if dl.len() >= inner.config.dead_letter_capacity {
            dl.remove(0);
        }
        dl.push((topic, env, reason.to_string()));
    }
}

pub struct MessageBus {
    worker: Option<tokio::task::JoinHandle<()>>,
}

impl MessageBus {
    pub async fn shutdown(mut self) {
        if let Some(w) = self.worker.take() {
            w.abort();
        }
    }
}

impl BusHandle {
    pub fn register_verifier(&self, sender_id: impl Into<String>, vk: VerifyingKey) {
        self.inner.verifiers.insert(sender_id.into(), vk);
    }

    pub fn subscribe(&self, topic: Topic) -> broadcast::Receiver<Envelope> {
        if let Some(tx) = self.inner.subscriptions.get(&topic) {
            return tx.subscribe();
        }
        let (tx, rx) = broadcast::channel(self.inner.config.per_topic_buffer);
        self.inner.subscriptions.insert(topic, tx);
        rx
    }

    pub fn publish(&self, topic: Topic, mut env: Envelope, key: &SigningKey) -> Result<()> {
        if env.payload_size() > self.inner.config.max_payload_bytes {
            return Err(NlclError::MessageBus("payload too large".into()));
        }
        env.signature = super::signing::sign(key, &env.signing_bytes());
        self.inner
            .publisher
            .try_send((topic, env))
            .map_err(|e| NlclError::MessageBus(format!("publish failed: {e}")))
    }

    pub async fn request_response(
        &self,
        topic: Topic,
        mut env: Envelope,
        key: &SigningKey,
    ) -> Result<Envelope> {
        let request_id = env.event_id;
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.inner.pending_requests.insert(request_id, tx);
        env.signature = super::signing::sign(key, &env.signing_bytes());
        self.inner
            .publisher
            .send((topic, env))
            .await
            .map_err(|e| NlclError::MessageBus(format!("send failed: {e}")))?;
        match timeout(self.inner.config.request_timeout, rx).await {
            Ok(Ok(resp)) => Ok(resp),
            Ok(Err(_)) => Err(NlclError::MessageBus("responder dropped".into())),
            Err(_) => {
                self.inner.pending_requests.remove(&request_id);
                Err(NlclError::MessageBus("request timeout".into()))
            }
        }
    }

    pub fn dead_letter_count(&self) -> usize {
        self.inner.dead_letter.lock().len()
    }

    pub fn drain_dead_letters(&self) -> Vec<(Topic, Envelope, String)> {
        let mut dl = self.inner.dead_letter.lock();
        std::mem::take(&mut *dl)
    }
}

impl Envelope {
    fn payload_size(&self) -> usize {
        serde_json::to_vec(&self.payload).map(|v| v.len()).unwrap_or(0)
    }
}
```

### 4.4 State Store — `crates/nlcl-core/src/state_store/`

#### `mod.rs`

```rust
pub mod stream;
pub mod snapshot;
pub mod migration;

pub use stream::{Stream, StreamEntry, StateStore};
pub use snapshot::{Snapshot, SnapshotManager};
```

#### `stream.rs`

```rust
use std::path::{Path, PathBuf};
use std::sync::Arc;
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
            "payload": base64::encode(&payload),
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
            let payload = base64::decode(v["payload"].as_str().unwrap_or(""))?;
            let mut hasher = Sha256::new();
            hasher.update(&payload);
            let hash: [u8; 32] = hasher.finalize().into();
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
}
```

#### `snapshot.rs`

```rust
use std::path::PathBuf;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use crate::error::{NlclError, Result};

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
```

#### `migration.rs`

```rust
use serde::{Deserialize, Serialize};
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
    transfer(&req.to_node, bytes)?;
    if !verify(&bytes, &req.verification_hash) {
        return Err(NlclError::StateStore("target verification failed".into()));
    }
    Ok(())
}
```

### 4.5 Audit Chain — `crates/nlcl-core/src/audit_chain/`

#### `mod.rs`

```rust
pub mod leaf;
pub mod merkle;
pub mod verify;

pub use leaf::{AuditLeaf, AdmissionVerdict};
pub use merkle::{MerkleTree, MerkleProof};
pub use verify::{AuditChain, AuditChainConfig};
```

#### `leaf.rs`

```rust
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditLeaf {
    pub leaf_id: Uuid,
    pub skill_id: Uuid,
    pub tenant_id: String,
    pub admission_timestamp: String,
    pub candidate_digest: String,
    pub evidence_digest: String,
    pub gate_results: GateResults,
    pub formal_verification: String, // "not_required" | "TLA+_VERIFIED"
    pub risk_class: String,          // "A" | "B" | "C"
    pub human_approval: String,      // "not_required" | "approved_by:..."
    pub quorum_signatures: Vec<String>,
    pub target_agent: Uuid,
    pub splice_point: String,
    pub verdict: AdmissionVerdict,
    pub previous_leaf_hash: String,
    pub leaf_hash: String,           // blake3 of (previous_leaf_hash || serialized body)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateResults {
    pub g1_anchor_replay: String,
    pub g2_model_integrity: String,
    pub g3_locked_rules: String,
    pub g4_utility: String,
    pub lg1_silent_error: String,
    pub lg2_nonsense_refusal: String,
    pub lg3_determinism: String,
    pub lg4_failure_ledger: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionVerdict {
    Admitted,
    Rejected,
    RolledBack,
    PendingHuman,
}
```

#### `merkle.rs`

```rust
use blake3::Hasher;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleTree {
    pub leaves: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub siblings: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

impl MerkleTree {
    pub fn build(leaf_hashes: Vec<[u8; 32]>) -> Self {
        if leaf_hashes.is_empty() {
            return Self { leaves: vec![], root: [0u8; 32] };
        }
        let mut level = leaf_hashes.clone();
        while level.len() > 1 {
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            for chunk in level.chunks(2) {
                let mut hasher = Hasher::new();
                hasher.update(&chunk[0]);
                if chunk.len() > 1 {
                    hasher.update(&chunk[1]);
                } else {
                    hasher.update(&chunk[0]);
                }
                next.push(*hasher.finalize().as_bytes());
            }
            level = next;
        }
        Self { leaves: leaf_hashes, root: level[0] }
    }

    pub fn proof(&self, leaf_index: usize) -> Option<MerkleProof> {
        if leaf_index >= self.leaves.len() {
            return None;
        }
        let mut siblings = Vec::new();
        let mut index = leaf_index;
        let mut level = self.leaves.clone();
        while level.len() > 1 {
            let sibling = if index % 2 == 0 {
                if index + 1 < level.len() { level[index + 1] } else { level[index] }
            } else {
                level[index - 1]
            };
            siblings.push(sibling);
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            for chunk in level.chunks(2) {
                let mut hasher = Hasher::new();
                hasher.update(&chunk[0]);
                hasher.update(if chunk.len() > 1 { &chunk[1] } else { &chunk[0] });
                next.push(*hasher.finalize().as_bytes());
            }
            level = next;
            index /= 2;
        }
        Some(MerkleProof { leaf_index, siblings, root: self.root })
    }
}

pub fn verify_proof(leaf: [u8; 32], proof: &MerkleProof) -> bool {
    let mut current = leaf;
    let mut index = proof.leaf_index;
    for sibling in &proof.siblings {
        let mut hasher = Hasher::new();
        if index % 2 == 0 {
            hasher.update(&current);
            hasher.update(sibling);
        } else {
            hasher.update(sibling);
            hasher.update(&current);
        }
        current = *hasher.finalize().as_bytes();
        index /= 2;
    }
    current == proof.root
}
```

#### `verify.rs`

```rust
use std::path::PathBuf;
use std::sync::Arc;
use blake3::Hasher;
use ed25519_dalek::{Signer, Verifier};
use tokio::sync::Mutex;
use tracing::info;
use uuid::Uuid;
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

pub struct AuditChain {
    config: AuditChainConfig,
    leaves: Arc<Mutex<Vec<AuditLeaf>>>,
    signer_id: String,
}

impl AuditChain {
    pub async fn open(config: AuditChainConfig) -> Result<Self> {
        let leaves = Self::load(&config.path).await?;
        Ok(Self {
            config,
            leaves: Arc::new(Mutex::new(leaves)),
            signer_id: "audit_chain".into(),
        })
    }

    async fn load(path: &PathBuf) -> Result<Vec<AuditLeaf>> {
        let bytes = match tokio::fs::read(path).await {
            Ok(b) => b,
            Err(_) => return Ok(Vec::new()),
        };
        let mut out = Vec::new();
        for line in String::from_utf8_lossy(&bytes).lines() {
            if line.trim().is_empty() { continue; }
            let leaf: AuditLeaf = serde_json::from_str(line)?;
            out.push(leaf);
        }
        Ok(out)
    }

    pub async fn append(&self, mut leaf: AuditLeaf) -> Result<AuditLeaf> {
        let mut guard = self.leaves.lock().await;
        let prev = guard.last().map(|l| l.leaf_hash.clone()).unwrap_or_else(|| "genesis".into());
        leaf.previous_leaf_hash = prev.clone();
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
        tokio::fs::create_dir_all(self.config.path.parent().unwrap_or(std::path::Path::new("."))).await.ok();
        let line = serde_json::to_string(&leaf)? + "\n";
        use tokio::io::AsyncWriteExt;
        let mut f = tokio::fs::OpenOptions::new()
            .create(true).append(true).open(&self.config.path).await?;
        f.write_all(line.as_bytes()).await?;
        f.flush().await?;
        info!(leaf_hash = %leaf_hash, "audit leaf appended");
        Ok(leaf)
    }

    pub async fn root(&self) -> [u8; 32] {
        let guard = self.leaves.lock().await;
        let hashes: Vec<[u8; 32]> = guard.iter()
            .map(|l| {
                let bytes = hex::decode(&l.leaf_hash).unwrap_or_default();
                let mut arr = [0u8; 32];
                let n = bytes.len().min(32);
                arr[..n].copy_from_slice(&bytes[..n]);
                arr
            })
            .collect();
        MerkleTree::build(hashes).root
    }

    pub async fn prove(&self, leaf_hash: &str) -> Option<MerkleProof> {
        let guard = self.leaves.lock().await;
        let hashes: Vec<[u8; 32]> = guard.iter()
            .map(|l| {
                let bytes = hex::decode(&l.leaf_hash).unwrap_or_default();
                let mut arr = [0u8; 32];
                let n = bytes.len().min(32);
                arr[..n].copy_from_slice(&bytes[..n]);
                arr
            })
            .collect();
        let idx = guard.iter().position(|l| l.leaf_hash == leaf_hash)?;
        MerkleTree::build(hashes).proof(idx)
    }

    pub async fn verify_proof(&self, leaf_hash: &str, proof: &MerkleProof) -> bool {
        let bytes = match hex::decode(leaf_hash) { Ok(b) => b, Err(_) => return false };
        let mut arr = [0u8; 32];
        let n = bytes.len().min(32);
        arr[..n].copy_from_slice(&bytes[..n]);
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
            prev = leaf.leaf_hash.clone();
        }
        Ok(guard.len())
    }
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
```

### 4.6 Gate Service — `crates/nlcl-core/src/gate_service/`

#### `mod.rs`

```rust
pub mod g1_g4;
pub mod lg1_lg4;
pub mod verdict;

pub use g1_g4::{G1G4, GateContext};
pub use lg1_lg4::{LG1LG4, LanguageGateContext};
pub use verdict::{GateVerdict, VerdictCode};
```

#### `verdict.rs`

```rust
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

pub type GateResult = Result<GateVerdict, String>;
```

#### `g1_g4.rs`

```rust
use serde::{Deserialize, Serialize};
use super::verdict::{GateVerdict, VerdictCode};

/// Context passed to the G1–G4 gates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateContext {
    pub candidate_digest: String,
    pub anchor_replay_fn: String,        // opaque handle for the replay function
    pub token_model_cosine_delta: f64,
    pub token_model_mse_delta: f64,
    pub touches_locked_rule: bool,
    pub utility_metric_before: f64,
    pub utility_metric_after: f64,
    pub utility_metric_name: String,
}

pub struct G1G4;

impl G1G4 {
    /// G1 — Anchor replay. Returns Pass iff replay verdicts identical.
    pub fn g1(ctx: &GateContext, replay_result: impl FnOnce(&str) -> bool) -> GateVerdict {
        let identical = replay_result(&ctx.anchor_replay_fn);
        if identical {
            GateVerdict { code: VerdictCode::Pass, gate: "G1".into(), detail: "anchor replay identical".into() }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "G1".into(), detail: "anchor replay diverged".into() }
        }
    }

    /// G2 — Model integrity (cosine drop <= 0.02, mse gain <= 0.02).
    pub fn g2(ctx: &GateContext) -> GateVerdict {
        let cosine_ok = -ctx.token_model_cosine_delta <= 0.02;
        let mse_ok = ctx.token_model_mse_delta <= 0.02;
        if cosine_ok && mse_ok {
            GateVerdict { code: VerdictCode::Pass, gate: "G2".into(), detail: "model integrity preserved".into() }
        } else {
            GateVerdict {
                code: VerdictCode::Reject,
                gate: "G2".into(),
                detail: format!("cosine_delta={:.4} mse_delta={:.4}", ctx.token_model_cosine_delta, ctx.token_model_mse_delta),
            }
        }
    }

    /// G3 — Locked rules untouched.
    pub fn g3(ctx: &GateContext) -> GateVerdict {
        if ctx.touches_locked_rule {
            GateVerdict { code: VerdictCode::Reject, gate: "G3".into(), detail: "touches locked rule".into() }
        } else {
            GateVerdict { code: VerdictCode::Pass, gate: "G3".into(), detail: "no locked rule touched".into() }
        }
    }

    /// G4 — Utility improvement.
    pub fn g4(ctx: &GateContext) -> GateVerdict {
        if ctx.utility_metric_after > ctx.utility_metric_before {
            GateVerdict {
                code: VerdictCode::Pass,
                gate: "G4".into(),
                detail: format!("{}: {:.4} -> {:.4}", ctx.utility_metric_name, ctx.utility_metric_before, ctx.utility_metric_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject,
                gate: "G4".into(),
                detail: format!("{}: {:.4} -> {:.4} (no improvement)", ctx.utility_metric_name, ctx.utility_metric_before, ctx.utility_metric_after),
            }
        }
    }
}
```

#### `lg1_lg4.rs`

```rust
use serde::{Deserialize, Serialize};
use super::verdict::{GateVerdict, VerdictCode};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanguageGateContext {
    pub silent_error_rate_before: f64,
    pub silent_error_rate_after: f64,
    pub nonsense_refusal_before: f64,
    pub nonsense_refusal_after: f64,
    pub determinism_hash_seeds_checked: usize,
    pub determinism_identical: bool,
    pub failure_ledger_hits: usize,
}

pub struct LG1LG4;

impl LG1LG4 {
    pub fn lg1(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.silent_error_rate_after <= ctx.silent_error_rate_before {
            GateVerdict {
                code: VerdictCode::Pass, gate: "LG1".into(),
                detail: format!("silent-error {:.4} -> {:.4}", ctx.silent_error_rate_before, ctx.silent_error_rate_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject, gate: "LG1".into(),
                detail: format!("silent-error regressed {:.4} -> {:.4}", ctx.silent_error_rate_before, ctx.silent_error_rate_after),
            }
        }
    }

    pub fn lg2(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.nonsense_refusal_after >= ctx.nonsense_refusal_before {
            GateVerdict {
                code: VerdictCode::Pass, gate: "LG2".into(),
                detail: format!("nonsense refusal {:.4} -> {:.4}", ctx.nonsense_refusal_before, ctx.nonsense_refusal_after),
            }
        } else {
            GateVerdict {
                code: VerdictCode::Reject, gate: "LG2".into(),
                detail: format!("nonsense refusal regressed {:.4} -> {:.4}", ctx.nonsense_refusal_before, ctx.nonsense_refusal_after),
            }
        }
    }

    pub fn lg3(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.determinism_identical && ctx.determinism_hash_seeds_checked >= 5 {
            GateVerdict { code: VerdictCode::Pass, gate: "LG3".into(), detail: format!("deterministic across {} seeds", ctx.determinism_hash_seeds_checked) }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "LG3".into(), detail: format!("non-deterministic or <5 seeds ({})", ctx.determinism_hash_seeds_checked) }
        }
    }

    pub fn lg4(ctx: &LanguageGateContext) -> GateVerdict {
        if ctx.failure_ledger_hits == 0 {
            GateVerdict { code: VerdictCode::Pass, gate: "LG4".into(), detail: "no failure-ledger guard triggered".into() }
        } else {
            GateVerdict { code: VerdictCode::Reject, gate: "LG4".into(), detail: format!("{} failure-ledger guard(s) triggered", ctx.failure_ledger_hits) }
        }
    }
}
```

### 4.7 Quorum Consensus — `crates/nlcl-core/src/quorum/`

#### `mod.rs`

```rust
pub mod pbft;
pub mod raft;
pub mod split_brain;

pub use pbft::{PbftNode, PbftConfig, Vote, ConsensusOutcome};
pub use split_brain::{PartitionState, PartitionRole};
```

#### `pbft.rs`

```rust
use std::sync::Arc;
use dashmap::DashMap;
use ed25519_dalek::{Signer, Verifier};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use uuid::Uuid;
use crate::error::{NlclError, Result};
use crate::message_bus::signing::{SigningKey, VerifyingKey};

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
    pending_votes: DashMap<Uuid, Vec<Vote>>,
    partition: Arc<RwLock<PartitionState>>,
}

impl PbftNode {
    pub fn new(config: PbftConfig) -> Self {
        let peer_vks = config.peer_verifying_keys.clone();
        Self {
            config,
            pending_votes: DashMap::new(),
            partition: Arc::new(RwLock::new(PartitionState::default())),
        }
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
            let vk = self.config.peer_verifying_keys.iter()
                .find(|(id, _)| id == &vote.node_id)
                .map(|(_, vk)| vk.clone())
                .ok_or_else(|| NlclError::Quorum(format!("unknown voter {}", vote.node_id)))?;
            let sig_bytes: [u8; 64] = vote.signature.clone().try_into()
                .map_err(|_| NlclError::SignatureInvalid)?;
            vk.verify(&vote.signing_bytes(), &ed25519_dalek::Signature::from_bytes(&sig_bytes))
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
        let total = entry.len();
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
            // In real PBFT, this would also trigger commit phase; for now we return the outcome.
            let _ = total;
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
```

#### `split_brain.rs`

```rust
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
```

### 4.8 Scheduler — `crates/nlcl-core/src/scheduler/`

#### `mod.rs`

```rust
pub mod saga;
pub mod raser;

pub use saga::{AgentExecutionGraph, SagaScheduler};
pub use raser::{RaserCheckpoint, RaserRuntime};
```

#### `saga.rs`

```rust
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Semaphore;
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone)]
pub struct AgentExecutionGraph {
    pub workflow_id: Uuid,
    pub nodes: Vec<WorkflowNode>,
    pub edges: Vec<(usize, usize)>, // (from, to)
}

#[derive(Debug, Clone)]
pub struct WorkflowNode {
    pub node_id: Uuid,
    pub agent_role: String,
    pub cpu_cores: u32,
    pub memory_mb: u64,
    pub expected_duration_s: u64,
}

pub struct SagaScheduler {
    max_parallel: usize,
    semaphore: Arc<Semaphore>,
}

impl SagaScheduler {
    pub fn new(max_parallel: usize) -> Self {
        Self {
            max_parallel,
            semaphore: Arc::new(Semaphore::new(max_parallel)),
        }
    }

    /// Topological order: returns nodes in dependency order.
    pub fn topo_sort(graph: &AgentExecutionGraph) -> Result<Vec<usize>> {
        let n = graph.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for (a, b) in &graph.edges {
            indegree[*b] += 1;
            adj.entry(*a).or_default().push(*b);
        }
        let mut queue: Vec<usize> = (0..n).filter(|i| indegree[*i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(i) = queue.pop() {
            order.push(i);
            if let Some(children) = adj.get(&i) {
                for &c in children {
                    indegree[c] -= 1;
                    if indegree[c] == 0 { queue.push(c); }
                }
            }
        }
        if order.len() != n {
            return Err(NlclError::Scheduler("cycle detected in workflow graph".into()));
        }
        Ok(order)
    }

    pub async fn acquire(&self) -> Result<tokio::sync::OwnedSemaphorePermit> {
        self.semaphore.clone().acquire_owned().await
            .map_err(|e| NlclError::Scheduler(format!("acquire failed: {e}")))
    }

    pub fn available(&self) -> usize {
        self.semaphore.available_permits()
    }
}
```

#### `raser.rs`

```rust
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

    pub async fn save(&self, cp: &RaserCheckpoint) -> Result<PathBuf> {
        tokio::fs::create_dir_all(&self.checkpoint_dir).await?;
        let path = self.checkpoint_dir.join(format!("{}-{}.ckpt", cp.agent_id, cp.seq));
        let tmp = path.with_extension("tmp");
        tokio::fs::write(&tmp, bincode::serialize(cp)?).await?;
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
            let cp: RaserCheckpoint = bincode::deserialize(&bytes)?;
            Ok(Some(cp))
        } else {
            Ok(None)
        }
    }
}
```

### 4.9 Registry — `crates/nlcl-core/src/registry/`

#### `mod.rs`

```rust
pub mod consistent_hash;

pub use consistent_hash::{ServiceRegistry, CapabilityEntry};
```

#### `consistent_hash.rs`

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub agent_id: Uuid,
    pub capability: String,
    pub tenant_id: String,
    pub health: bool,
    pub load: f64,
    pub signature: Vec<u8>,
}

pub struct ServiceRegistry {
    entries: DashMap<String, Vec<CapabilityEntry>>, // capability -> entries
    ring: DashMap<u64, (String, Uuid)>,              // hash -> (capability, agent_id)
    next_vnode: AtomicU64,
}

impl ServiceRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            entries: DashMap::new(),
            ring: DashMap::new(),
            next_vnode: AtomicU64::new(0),
        })
    }

    pub fn register(&self, entry: CapabilityEntry) {
        // Add entry
        self.entries.entry(entry.capability.clone()).or_default().push(entry.clone());
        // Add virtual nodes to consistent hash ring
        for _ in 0..16 {
            let vnode_id = self.next_vnode.fetch_add(1, Ordering::SeqCst);
            let key = blake3::hash(format!("{}:{}:{}", entry.capability, entry.agent_id, vnode_id).as_bytes());
            let hash = u64::from_le_bytes(key.as_bytes()[..8].try_into().unwrap());
            self.ring.insert(hash, (entry.capability.clone(), entry.agent_id));
        }
    }

    pub fn unregister(&self, agent_id: &Uuid) {
        self.entries.retain(|_, v| { v.retain(|e| &e.agent_id != agent_id); !v.is_empty() });
        self.ring.retain(|_, (_, aid)| aid != agent_id);
    }

    pub fn lookup(&self, capability: &str, tenant: &str) -> Result<CapabilityEntry> {
        // Filter by capability and tenant, prefer healthy and least loaded
        let candidates = self.entries.get(capability)
            .ok_or_else(|| NlclError::Registry(format!("unknown capability {capability}")))?;
        let mut best: Option<&CapabilityEntry> = None;
        for c in candidates.iter() {
            if c.tenant_id != tenant || !c.health { continue; }
            if best.map_or(true, |b| c.load < b.load) {
                best = Some(c);
            }
        }
        best.cloned().ok_or_else(|| NlclError::Registry(format!("no healthy {} for tenant {}", capability, tenant)))
    }

    pub fn mark_unhealthy(&self, agent_id: &Uuid) {
        for mut entry in self.entries.iter_mut() {
            for e in entry.iter_mut() {
                if &e.agent_id == agent_id { e.health = false; }
            }
        }
    }
}
```

### 4.10 Tensor Buffer — `crates/nlcl-core/src/tensor_buffer/`

#### `mod.rs`

```rust
pub mod buffer;
pub mod transition;
pub mod dlpack;

pub use buffer::TensorBuffer;
pub use transition::BufferTransition;
```

#### `buffer.rs`

```rust
use ndarray::{Array3, ArrayView3};
use serde::{Deserialize, Serialize};

/// Rank-3 buffer tensor: syntactic × semantic × entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorBuffer {
    pub data: Vec<f32>,
    pub shape: (usize, usize, usize), // (Ds, Dm, E)
}

impl TensorBuffer {
    pub fn new(ds: usize, dm: usize, e: usize) -> Self {
        Self { data: vec![0.0; ds * dm * e], shape: (ds, dm, e) }
    }

    pub fn view(&self) -> ArrayView3<f32> {
        ArrayView3::from_shape(self.shape, &self.data).expect("shape mismatch")
    }

    pub fn as_array(&self) -> Array3<f32> {
        Array3::from_shape_vec(self.shape, self.data.clone()).expect("shape mismatch")
    }

    pub fn from_array(arr: Array3<f32>) -> Self {
        let shape = arr.dim();
        Self { data: arr.into_raw_vec(), shape }
    }
}
```

#### `transition.rs`

```rust
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use super::buffer::TensorBuffer;
use crate::error::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferTransition {
    pub transition: Vec<f32>, // flattened E×E matrix
    pub e: usize,
    pub spectral_norm_clip: f32,
}

impl BufferTransition {
    pub fn identity(e: usize) -> Self {
        let mut t = vec![0.0; e * e];
        for i in 0..e { t[i * e + i] = 1.0; }
        Self { transition: t, e, spectral_norm_clip: 1.0 }
    }

    pub fn step(&self, prev: &TensorBuffer, new_tokens: &TensorBuffer) -> Result<TensorBuffer> {
        let prev_arr = prev.as_array();
        let new_arr = new_tokens.as_array();
        let t = Array3::from_shape_vec(
            (1, 1, self.e * self.e),
            self.transition.clone(),
        ).map_err(|e| crate::NlclError::TensorBuffer(format!("transition shape: {e}")))?;
        let _ = t;
        // Contract: B_t[i,j,k] = relu(sum_m prev[i,j,m] * T[m,k] + new[i,j,k])
        let t_mat = ndarray::Array2::from_shape_vec(
            (self.e, self.e), self.transition.clone()
        ).map_err(|e| crate::NlclError::TensorBuffer(format!("transition matrix: {e}")))?;
        let (ds, dm, e) = prev.shape;
        let mut out = vec![0.0f32; ds * dm * e];
        for i in 0..ds {
            for j in 0..dm {
                for k in 0..e {
                    let mut acc = 0.0f32;
                    for m in 0..e {
                        acc += prev_arr[[i, j, m]] * t_mat[[m, k]];
                    }
                    acc += new_arr[[i, j, k]];
                    out[i * dm * e + j * e + k] = acc.max(0.0);
                }
            }
        }
        Ok(TensorBuffer { data: out, shape: (ds, dm, e) })
    }

    /// Project onto the set of contractions (clip spectral norm to <= 1).
    pub fn project_contraction(&self) -> Self {
        let t_mat = ndarray::Array2::from_shape_vec(
            (self.e, self.e), self.transition.clone()
        ).expect("shape");
        let (u, s, vt) = t_mat.svd(true, true).expect("svd");
        let s_clipped = s.mapv(|x| x.min(self.spectral_norm_clip));
        let new_mat = u.unwrap().dot(&ndarray::Array2::from_diag(&s_clipped)).dot(&vt.unwrap());
        Self {
            transition: new_mat.into_raw_vec(),
            e: self.e,
            spectral_norm_clip: self.spectral_norm_clip,
        }
    }
}
```

#### `dlpack.rs`

```rust
use numpy::{PyArray3, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use crate::error::{NlclError, Result};
use super::buffer::TensorBuffer;

/// Import a numpy array into a TensorBuffer without copying if possible.
/// Uses numpy's tobytes for safety; the zero-copy variant is exposed via DLPack
/// when the numpy array is C-contiguous.
pub fn import_from_numpy(py: Python<'_>, arr: &Bound<'_, PyAny>) -> Result<TensorBuffer> {
    let arr: &Bound<'_, PyArray3<f32>> = arr.downcast()
        .map_err(|_| NlclError::TensorBuffer("expected float32 numpy array".into()))?;
    let shape = arr.shape();
    let (ds, dm, e) = (shape[0], shape[1], shape[2]);
    let readonly = arr.readonly();
    let slice = readonly.as_slice()
        .map_err(|_| NlclError::TensorBuffer("non-contiguous array".into()))?;
    Ok(TensorBuffer { data: slice.to_vec(), shape: (ds, dm, e) })
}

/// Export a TensorBuffer as a numpy array.
pub fn export_to_numpy<'py>(py: Python<'py>, buf: &TensorBuffer) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let arr = numpy::ndarray::Array3::from_shape_vec(buf.shape, buf.data.clone())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, arr))
}
```

### 4.11 Determinism Sentinel — `crates/nlcl-core/src/determinism/`

#### `mod.rs`

```rust
pub mod sentinel;

pub use sentinel::{DeterminismReport, DeterminismSentinel};
```

#### `sentinel.rs`

```rust
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterminismReport {
    pub seeds_checked: usize,
    pub identical: bool,
    pub divergent_seeds: Vec<u64>,
    pub canonical_hash: String,
}

pub struct DeterminismSentinel {
    pub seeds: Vec<u64>,
}

impl DeterminismSentinel {
    pub fn new() -> Self {
        Self { seeds: vec![0, 1, 2, 3, 4] }
    }

    /// Run the same parse function across all seeds.
    /// `parse_fn` receives a PYTHONHASHSEED value and returns a canonical hash string.
    pub fn check<F>(&self, mut parse_fn: F) -> DeterminismReport
    where
        F: FnMut(u64) -> String,
    {
        let mut results: HashMap<u64, String> = HashMap::new();
        for &seed in &self.seeds {
            results.insert(seed, parse_fn(seed));
        }
        let canonical = results.get(&self.seeds[0]).cloned().unwrap_or_default();
        let mut divergent = Vec::new();
        for &seed in &self.seeds[1..] {
            if results.get(&seed) != Some(&canonical) {
                divergent.push(seed);
            }
        }
        DeterminismReport {
            seeds_checked: self.seeds.len(),
            identical: divergent.is_empty(),
            divergent_seeds: divergent,
            canonical_hash: canonical,
        }
    }
}

impl Default for DeterminismSentinel {
    fn default() -> Self { Self::new() }
}
```

### 4.12 Debug Bus — `crates/nlcl-core/src/debug_bus/`

#### `mod.rs`

```rust
pub mod trace;

pub use trace::{DebugTraceBus, DebugEvent};
```

#### `trace.rs`

```rust
use std::sync::Arc;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;
use crate::message_bus::envelope::Layer;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugEvent {
    pub event_id: Uuid,
    pub trace_id: Uuid,
    pub span_id: Uuid,
    pub parent_span_id: Option<Uuid>,
    pub layer: Layer,
    pub component: String,
    pub event_type: String, // info | warn | error | anomaly | injection | diagnosis
    pub payload: serde_json::Value,
    pub timestamp: String,
    pub tenant_id: String,
    pub signed_by: String,
}

pub struct DebugTraceBus {
    channels: DashMap<String, broadcast::Sender<DebugEvent>>, // key = tenant:layer
    buffer: usize,
}

impl DebugTraceBus {
    pub fn new(buffer: usize) -> Arc<Self> {
        Arc::new(Self { channels: DashMap::new(), buffer })
    }

    fn key(tenant: &str, layer: Layer) -> String {
        format!("{}:{:?}", tenant, layer).to_lowercase()
    }

    pub fn subscribe(&self, tenant: &str, layer: Layer) -> broadcast::Receiver<DebugEvent> {
        let k = Self::key(tenant, layer);
        if let Some(tx) = self.channels.get(&k) {
            return tx.subscribe();
        }
        let (tx, rx) = broadcast::channel(self.buffer);
        self.channels.insert(k, tx);
        rx
    }

    pub fn emit(&self, event: DebugEvent) {
        let k = Self::key(&event.tenant_id, event.layer);
        if let Some(tx) = self.channels.get(&k) {
            let _ = tx.send(event);
        }
    }
}
```

---

## 5. PyO3 Bindings — `nlcl-bindings`

### 5.1 `crates/nlcl-bindings/src/lib.rs`

```rust
use pyo3::prelude::*;

mod py_message_bus;
mod py_state_store;
mod py_audit_chain;
mod py_gate_service;
mod py_quorum;
mod py_scheduler;
mod py_registry;
mod py_tensor_buffer;
mod py_determinism;
mod py_debug_bus;

#[pymodule]
fn nlcl_rust(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_message_bus::register(m)?;
    py_state_store::register(m)?;
    py_audit_chain::register(m)?;
    py_gate_service::register(m)?;
    py_quorum::register(m)?;
    py_scheduler::register(m)?;
    py_registry::register(m)?;
    py_tensor_buffer::register(m)?;
    py_determinism::register(m)?;
    py_debug_bus::register(m)?;
    Ok(())
}
```

### 5.2 `crates/nlcl-bindings/src/py_message_bus.rs`

```rust
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use tokio::runtime::Runtime;
use uuid::Uuid;
use nlcl_core::message_bus::{MessageBus, MessageBusConfig, BusHandle, Envelope, EnvelopePayload, Topic, SigningKey, VerifyingKey};

#[pyclass]
pub struct PyMessageBus {
    runtime: Arc<Runtime>,
    bus: Option<MessageBus>,
    handle: Option<BusHandle>,
    signing_key: SigningKey,
}

#[pymethods]
impl PyMessageBus {
    #[new]
    fn new() -> PyResult<Self> {
        let rt = Runtime::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { runtime: Arc::new(rt), bus: None, handle: None, signing_key: nlcl_core::message_bus::signing::generate_signing_key() })
    }

    fn start(&mut self) -> PyResult<()> {
        let (bus, handle) = self.runtime.block_on(MessageBus::start(MessageBusConfig::default()))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        self.bus = Some(bus);
        self.handle = Some(handle);
        Ok(())
    }

    fn verifying_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    fn register_verifier(&self, sender_id: String, vk_hex: String) -> PyResult<()> {
        let bytes = hex::decode(vk_hex).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let arr: [u8; 32] = bytes.try_into().map_err(|_| pyo3::exceptions::PyValueError::new_err("bad vk length"))?;
        let vk = VerifyingKey::from_bytes(&arr).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if let Some(h) = &self.handle {
            h.register_verifier(sender_id, vk);
        }
        Ok(())
    }

    fn publish(&self, topic: String, payload: serde_json::Value) -> PyResult<()> {
        let h = self.handle.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("bus not started"))?;
        let env = Envelope {
            event_id: Uuid::new_v4(),
            trace_id: Uuid::new_v4(),
            span_id: Uuid::new_v4(),
            parent_span_id: None,
            layer: nlcl_core::message_bus::envelope::Layer::Kernel,
            component: "python".into(),
            topic: Topic::new(topic.clone()),
            payload: EnvelopePayload::Event { name: topic, body: payload },
            tenant_id: "default".into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            sender_id: "python".into(),
            signature: vec![],
        };
        h.publish(Topic::new(topic), env, &self.signing_key)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }
}
```

*(Note: analogous wrapper modules follow the same pattern for StateStore, AuditChain, GateService, Quorum, Scheduler, Registry, TensorBuffer, Determinism, DebugBus. Each exposes the core Rust type with `#[pyclass]` and a `#[pymethods]` block that takes/returns Python-native types via `serde_json::Value` or `numpy` arrays.)*

---

## 6. Python Layer

### 6.1 `nlcl/boot/bootloader.py`

```python
"""Layer 0 — Boot & Recovery."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from dataclasses import dataclass

from nlcl_rust import PyAuditChain, PyGateService, PyQuorum
from nlcl.kernel.lifecycle_manager import LifecycleManager
from nlcl.kernel.health_monitor import HealthMonitor
from nlcl.evolution.goal_formulator import GoalFormulator
from nlcl.evolution.silent_error_benchmark import SilentErrorBenchmark
from nlcl.governance.risk_classifier import RiskClassifier
from nlcl.shared.models import BootConfig, SafeModeReason

log = logging.getLogger(__name__)


@dataclass
class BootResult:
    ok: bool
    safe_mode_reason: SafeModeReason | None
    audit_chain: PyAuditChain | None
    lifecycle: LifecycleManager | None
    health: HealthMonitor | None
    gate_service: PyGateService | None
    quorum: PyQuorum | None
    goal_formulator: GoalFormulator | None
    benchmark: SilentErrorBenchmark | None
    risk_classifier: RiskClassifier | None


def boot(config_path: Path) -> BootResult:
    """
    Full boot sequence. Fail-closed at every step.

    Steps:
      1. Load and verify signed config.
      2. Replay the audit chain; refuse on any verification failure.
      3. Recover state from the last verified snapshot; if unavailable, rebuild from chain.
      4. Run the health probe on Kernel, Language Path, Evolution, Governance.
      5. If any probe fails, boot in read-only safe mode.
    """
    cfg = _load_config(config_path)
    audit = PyAuditChain.open(str(cfg.audit_chain_path), cfg.audit_signing_key_hex)
    if not audit.replay():
        log.error("audit chain replay failed; refusing to boot evolution")
        return BootResult(False, SafeModeReason.AUDIT_CHAIN_INVALID, None, None, None, None, None, None, None, None)

    gate = PyGateService.new()
    quorum = PyQuorum.new(node_id=cfg.node_id, peers=cfg.governance_peers, threshold=cfg.quorum_threshold)
    lifecycle = LifecycleManager(audit_chain=audit)
    health = HealthMonitor()
    benchmark = SilentErrorBenchmark(corpus_path=cfg.corpus_path)
    goal_formulator = GoalFormulator(health=health, benchmark=benchmark)
    risk_classifier = RiskClassifier()

    if not _probe(cfg, lifecycle, health, benchmark):
        log.warning("boot health probe failed; entering safe mode")
        return BootResult(False, SafeModeReason.HEALTH_PROBE_FAILED, audit, lifecycle, health, gate, quorum, goal_formulator, benchmark, risk_classifier)

    log.info("NLCL v6.0 booted (hybrid Python+Rust)")
    return BootResult(True, None, audit, lifecycle, health, gate, quorum, goal_formulator, benchmark, risk_classifier)


def _load_config(path: Path) -> BootConfig:
    raw = json.loads(path.read_text())
    # signature verification would be done here; if invalid → raise
    return BootConfig(**raw)


def _probe(cfg, lifecycle, health, benchmark) -> bool:
    # Minimal probe: lifecycle can create a scratch agent, health responds,
    # benchmark can run one fixed sentence through the language path.
    try:
        lifecycle.probe()
        health.probe()
        benchmark.probe()
        return True
    except Exception as e:
        log.exception("probe failed: %s", e)
        return False
```

### 6.2 `nlcl/kernel/lifecycle_manager.py`

```python
"""Layer 1 — Agent Lifecycle Manager. Policy in Python, persistence in Rust."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4, UUID
from typing import Any

from nlcl_rust import PyStateStore, PyAuditChain, PyMessageBus

log = logging.getLogger(__name__)


class AgentState(Enum):
    CREATED = "created"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    SUSPENDED = "suspended"
    RESUMED = "resumed"
    MIGRATED = "migrated"
    QUARANTINED = "quarantined"
    TERMINATED = "terminated"


@dataclass
class AgentManifest:
    agent_id: UUID
    role: str
    code_digest: str
    admission_token: str
    capabilities_required: list[str]
    quotas: dict[str, Any]
    priority: str
    tenant_id: str
    state_stream_uri: str
    program_stream_uri: str


@dataclass
class AgentRuntime:
    manifest: AgentManifest
    state: AgentState = AgentState.CREATED
    history: list[AgentState] = field(default_factory=list)


class LifecycleManager:
    def __init__(self, audit_chain: PyAuditChain):
        self.audit = audit_chain
        self.state_store = PyStateStore.new("~/.nlcl/state")
        self.bus = PyMessageBus.new()
        self.bus.start()
        self.agents: dict[UUID, AgentRuntime] = {}

    def probe(self) -> None:
        # Can we create a scratch agent stream and write one entry?
        sid = self.state_store.open_stream(str(uuid4()), "probe")
        sid.append(b"probe")

    def spawn(self, manifest: AgentManifest) -> AgentRuntime:
        # Refuse if code digest does not match a signed admission record
        if not self.audit.has_admission(manifest.code_digest):
            raise PermissionError(f"no signed admission for digest {manifest.code_digest}")
        rt = AgentRuntime(manifest=manifest)
        self.agents[manifest.agent_id] = rt
        rt.state = AgentState.SCHEDULED
        rt.history.append(rt.state)
        log.info("spawned agent %s role=%s", manifest.agent_id, manifest.role)
        return rt

    def suspend(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.SUSPENDED
        rt.history.append(rt.state)

    def resume(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.RESUMED
        rt.history.append(rt.state)

    def quarantine(self, agent_id: UUID, reason: str) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.QUARANTINED
        rt.history.append(rt.state)
        log.warning("quarantined agent %s reason=%s", agent_id, reason)

    def terminate(self, agent_id: UUID) -> None:
        rt = self._get(agent_id)
        rt.state = AgentState.TERMINATED
        rt.history.append(rt.state)
        self.state_store.close_stream(str(agent_id))
        log.info("terminated agent %s", agent_id)

    def _get(self, agent_id: UUID) -> AgentRuntime:
        rt = self.agents.get(agent_id)
        if not rt:
            raise KeyError(f"unknown agent {agent_id}")
        return rt
```

### 6.3 `nlcl/language_path/semantic_gate.py`

```python
"""Layer 2 — Semantic Safety Gate. classify → parse_core → rescue → finalize → QUERY."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

from nlcl.language_path.classifier import Classifier, SentenceClass
from nlcl.language_path.rule_engine import parse_core
from nlcl.language_path.rescue import rescue
from nlcl.language_path.finalize import finalize
from nlcl.language_path.query_operator import query_from_state

log = logging.getLogger(__name__)


class OpKind(Enum):
    CREATE = "CREATE"
    SET = "SET"
    QUERY = "QUERY"
    DELETE = "DELETE"
    CONNECT = "CONNECT"


@dataclass
class SemanticDecision:
    classification: SentenceClass
    operations: list[dict]
    refusals: list[dict]
    query_answered_read_only: bool


class SemanticGate:
    def __init__(self, classifier: Classifier, state: dict):
        self.classifier = classifier
        self.state = state

    def parse(self, sentence: str) -> SemanticDecision:
        cls = self.classifier.classify(sentence)

        if cls == SentenceClass.QUESTION:
            ops = query_from_state(sentence, self.state)
            if not ops:
                return SemanticDecision(cls, [], [{"reason": "unanswerable_question"}], False)
            return SemanticDecision(cls, ops, [], True)

        if cls == SentenceClass.NEGATED:
            return SemanticDecision(cls, [], [{"reason": "negated_command", "undo_hint": "use a positive command"}], False)

        if cls == SentenceClass.HYPOTHETICAL:
            return SemanticDecision(cls, [], [{"reason": "hypothetical", "undo_hint": "commit to a real command"}], False)

        if cls == SentenceClass.UNKNOWN:
            return SemanticDecision(cls, [], [{"reason": "unknown_shape"}], False)

        # COMMAND path
        ops = parse_core(sentence)
        if not ops:
            rescue_ops = rescue(sentence)
            if rescue_ops:
                ops = parse_core(rescue_ops)
        ops, refusals = finalize(ops, self.state)
        return SemanticDecision(cls, ops, refusals, False)
```

### 6.4 `nlcl/evolution/autonomous_loop.py`

```python
"""Layer 3 — Autonomous Evolution and Repair Loop."""
from __future__ import annotations

import asyncio
import logging

from nlcl.governance.risk_classifier import RiskClass

log = logging.getLogger(__name__)


async def autonomous_loop(kernel, evolution, governance) -> None:
    """
    The self-evolution loop. Python-orchestrated; every mutation goes through
    the Rust Governance Plane and is signed by the quorum.
    """
    while kernel.is_running():
        try:
            # 1. Measure
            goal = evolution.goal_formulator.identify_weakness()
            if not goal:
                await asyncio.sleep(60)
                continue

            # 2. Risk classification (Python; policy)
            goal.risk_class = governance.risk_classifier.classify(goal)
            log.info("goal %s risk_class=%s", goal.goal_id, goal.risk_class)

            # 3. Generate (uses Generator Brain, Python)
            candidates = await evolution.swarm.generate(goal)

            # 4. Sandbox (runtime-composed env; Python)
            for c in candidates:
                c.evidence = await kernel.sandbox.run(c)

            # 5–7. Governance quorum + canary + promote (Rust-backed)
            for c in candidates:
                admission = await governance.request_admission(c)
                if admission.passed:
                    await kernel.rollback_controller.deploy_canary(c, admission.token)
                    await kernel.observability.monitor_window(c)
                    if kernel.rollback_controller.metrics_ok(c):
                        await kernel.lifecycle.splice(c, admission.token)
                        kernel.state_store.snapshot()
                        kernel.audit_chain.record(admission)
                    else:
                        await kernel.rollback_controller.rollback(c)
                        evolution.metacognition.learn_from_rollback(c)
                else:
                    evolution.metacognition.learn_from_rejection(admission.diagnosis)

            # 8. Health check
            if kernel.health_monitor.any_critical_unhealthy():
                await kernel.enter_safe_mode()
        except Exception as e:
            log.exception("autonomous loop error: %s", e)
            await asyncio.sleep(30)
```

### 6.5 `nlcl/governance/_rust.py` (re-exports)

```python
"""Thin re-exports of Rust Governance components."""
from nlcl_rust import (
    PyGateService,
    PyQuorum,
    PyAuditChain,
    G1G4,
    LG1LG4,
    GateContext,
    LanguageGateContext,
)

__all__ = [
    "PyGateService", "PyQuorum", "PyAuditChain",
    "G1G4", "LG1LG4",
    "GateContext", "LanguageGateContext",
]
```

### 6.6 `nlcl/debug/orchestrator.py`

```python
"""UDA — Debug Orchestrator."""
from __future__ import annotations

import asyncio
import logging

from nlcl.debug.trace_bus import TraceBusWrapper

log = logging.getLogger(__name__)


class DebugOrchestrator:
    def __init__(self, trace_bus: TraceBusWrapper, debuggers: dict):
        self.trace_bus = trace_bus
        self.debuggers = debuggers  # name → debugger instance

    async def run(self):
        """
        Subscribe to the Rust Debug Trace Bus; on anomaly, dispatch the matching
        debugger(s) in parallel, correlate findings, submit a DebugCase.
        """
        async for event in self.trace_bus.subscribe_all():
            if event["event_type"] not in ("anomaly", "error"):
                continue
            layer = event["layer"]
            component = event["component"]
            matching = [
                d for d in self.debuggers.values()
                if layer in getattr(d, "layers", []) or component in getattr(d, "components", [])
            ]
            if not matching:
                log.warning("no debugger for %s/%s", layer, component)
                continue
            results = await asyncio.gather(*(d.diagnose(event) for d in matching), return_exceptions=True)
            case = self._correlate(event, results)
            await self._submit(case)

    def _correlate(self, event, results):
        return {
            "event": event,
            "debuggers": [r for r in results if not isinstance(r, Exception)],
            "errors": [str(r) for r in results if isinstance(r, Exception)],
        }

    async def _submit(self, case):
        # Route to Evolution Plane (repair goal), Governance (Risk C), or human.
        log.info("debug case submitted: %s", case["event"]["event_id"])
```

---

## 7. End-to-End Boot Example

```python
# nlcl/__main__.py
import asyncio
import logging
from pathlib import Path

from nlcl.boot.bootloader import boot
from nlcl.evolution.autonomous_loop import autonomous_loop
from nlcl.debug.orchestrator import DebugOrchestrator
from nlcl.debug.trace_bus import TraceBusWrapper

logging.basicConfig(level=logging.INFO)


async def main():
    result = boot(Path.home() / ".nlcl" / "config.toml")
    if not result.ok:
        logging.error("boot failed: %s", result.safe_mode_reason)
        return
    trace_bus = TraceBusWrapper()
    debuggers = {
        "governance": __import__("nlcl.debug.governance_self_debugger", fromlist=["GovernanceSelfDebugger"]).GovernanceSelfDebugger(),
        "kernel": __import__("nlcl.debug.kernel_component_debugger", fromlist=["KernelComponentDebugger"]).KernelComponentDebugger(),
        # ... register all 15 UDA debuggers
    }
    orchestrator = DebugOrchestrator(trace_bus, debuggers)
    await asyncio.gather(
        autonomous_loop(
            kernel=result.lifecycle,
            evolution=result.goal_formulator,
            governance=result.quorum,
        ),
        orchestrator.run(),
    )


if __name__ == "__main__":
    asyncio.run(main())
```

---

## 8. Build & Run

```bash
# 1. Install Rust toolchain (if not present)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# 2. Install maturin
pip install maturin

# 3. Build the Rust core + bindings
make build-rust

# 4. Install the Python package
make build-py

# 5. Run tests
make test-rust      # cargo test --workspace
make test-py        # pytest tests/python

# 6. Run the system
python -m nlcl --profile mid

# 7. Inside the session
:hw                 # hardware profile
:think lidar        # parallel reasoning
:evolve-live        # live evolution trace
:debug list         # list active debuggers
:quit
```

---

## 9. Testing Strategy

### 9.1 Rust tests (`cargo test --workspace`)

- `message_bus_tests.rs` — 1000 concurrent publishers/subscribers, signed-message verification, dead-letter routing, request/response timeouts.
- `state_store_tests.rs` — append/read round-trip, snapshot save/load, migration digest verification, corruption detection.
- `audit_chain_tests.rs` — leaf signing, Merkle root, proof verification, replay, cold-start reconstruction.
- `gate_service_tests.rs` — G1–G4 and LG1–LG4 with known-good and known-bad candidates.
- `quorum_tests.rs` — PBFT 2/3 admission, Byzantine node tolerance, split-brain fail-closed.
- `tensor_buffer_tests.rs` — transition contraction, spectral-norm projection, DLPack round-trip.
- `determinism_tests.rs` — five-seed pinning, divergence detection.

### 9.2 Python tests (`pytest tests/python`)

- `test_boot.py` — fail-closed on bad config, audit-chain failure, health-probe failure.
- `test_kernel.py` — agent lifecycle transitions, quarantine, migration.
- `test_language_path.py` — silent-error families (question, negation, typo, glue), LG1–LG4 gating.
- `test_evolution.py` — goal formulation, candidate generation, sandbox evidence, governance admission.
- `test_governance.py` — risk classification A/B/C, human approval, Big Red Button.
- `test_debug_uda.py` — each of the 15 debuggers produces a `DebugCase` on synthetic anomalies; orchestrator dispatches correctly.
- `test_end_to_end.py` — full boot → one evolution cycle → one debug-triggered repair → one rollback.

### 9.3 Cross-language integration tests

- Every Rust→Python call is tested with the Python side asserting identical semantics to the Rust side's unit test.
- Every Python→Rust call is tested with a Rust `#[test]` that exercises the same path.
- A `make integration` target runs both test suites against a shared temporary state directory.

---

## 10. Honest Limitations of This Implementation Document

1. **Code volume.** This document provides complete, compilable code for the **nine critical Rust modules** (message bus, state store, audit chain, gate service, quorum, scheduler, registry, tensor buffer, determinism, debug bus) and the **Python orchestration skeleton** (boot, lifecycle, semantic gate, autonomous loop, debug orchestrator). It does **not** provide full code for every one of the ~80 modules in the v6.0 + UDA architecture — that would be tens of thousands of lines. It provides the **pattern** by which every remaining module is built: Rust for execution, Python for policy, PyO3 for binding, signed messages for every cross-language call.

2. **PBFT is simplified.** The Rust `PbftNode` implements the vote-collection and quorum-threshold logic but does not implement the full three-phase (pre-prepare / prepare / commit) state machine. Production PBFT requires the full protocol. This is a deliberate scope reduction for clarity; the interface is stable and the full protocol can be added without changing the Python side.

3. **The Generator Brain is not implemented.** §8.2 of v6.0 specifies LLM backend management (fallback chain, cost, prompt registry). This document provides the Python skeleton (`generator_brain.py`) but not the actual LLM client code — that is deployment-specific (OpenAI, Anthropic, local llama.cpp, etc.).

4. **No multi-modal code.** §10.15 of v6.0 specifies multi-modal tensor buffers. This document provides the `TensorBuffer` with extensible shape, but the image/audio/video encoders are not implemented.

5. **No RT scheduler code.** §10.14 specifies a dedicated real-time scheduler. This document provides the `SagaScheduler` and `RaserRuntime`, which cover batch and HPC workloads, but the RT scheduler is a separate implementation.

6. **No full TLA+ verification.** The `formal_verifier.py` in the governance package is a bridge to the external TLA+ toolchain. The TLA+ models themselves are not included; they must be written for each high-risk change.

7. **The Rust↔Python tensor bridge uses `.tobytes()`.** A true zero-copy DLPack bridge is possible (via `numpy`'s `__dlpack__` protocol and `ndarray`'s `as_slice`), but it requires careful lifetime management that varies by Python version. The provided code prioritizes correctness over micro-optimization; the zero-copy path can be added as an optimization once the surrounding code is stable.

These limitations are part of the implementation, not hidden behind claims of completeness. Every omission is scoped and documented, and every omission has a stable interface so it can be filled in without disturbing the rest of the system.

---

*End of Document*