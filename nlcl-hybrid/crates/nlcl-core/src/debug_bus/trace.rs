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
        format!("{}:{}", tenant, layer.name())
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

    pub fn channels(&self) -> Vec<String> {
        self.channels.iter().map(|c| c.key().clone()).collect()
    }
}
