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

impl Layer {
    pub fn from_name(s: &str) -> Option<Layer> {
        match s.to_ascii_lowercase().as_str() {
            "kernel" => Some(Layer::Kernel),
            "language" => Some(Layer::Language),
            "evolution" => Some(Layer::Evolution),
            "governance" => Some(Layer::Governance),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Layer::Kernel => "kernel",
            Layer::Language => "language",
            Layer::Evolution => "evolution",
            Layer::Governance => "governance",
        }
    }
}

impl Envelope {
    /// Canonical bytes used for signing/verification.
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut clone = self.clone();
        clone.signature = vec![];
        serde_json::to_vec(&clone).unwrap_or_default()
    }

    pub fn payload_size(&self) -> usize {
        serde_json::to_vec(&self.payload).map(|v| v.len()).unwrap_or(0)
    }
}
