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
