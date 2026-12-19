use std::sync::Arc;
use std::time::Duration;
use dashmap::DashMap;
use tokio::sync::{broadcast, mpsc};
use tokio::time::timeout;
use tracing::warn;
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
            Some(v) => *v,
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

    /// Take the worker task out (used by the PyO3 binding to own the shutdown).
    pub fn into_worker(mut self) -> Option<tokio::task::JoinHandle<()>> {
        self.worker.take()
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

    pub fn topics(&self) -> Vec<String> {
        self.inner.subscriptions.iter().map(|t| t.key().0.clone()).collect()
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

    pub fn dead_letter_reasons(&self) -> Vec<String> {
        self.inner.dead_letter.lock().iter().map(|(_, _, r)| r.clone()).collect()
    }

    pub fn drain_dead_letters(&self) -> Vec<(Topic, Envelope, String)> {
        let mut dl = self.inner.dead_letter.lock();
        std::mem::take(&mut *dl)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::envelope::Layer;

    #[tokio::test]
    async fn unknown_sender_is_dead_lettered() {
        let (bus, handle) = MessageBus::start(MessageBusConfig::default()).await.unwrap();
        let key = super::super::signing::generate_signing_key();
        let env = Envelope {
            event_id: Uuid::new_v4(), trace_id: Uuid::new_v4(), span_id: Uuid::new_v4(),
            parent_span_id: None, layer: Layer::Kernel, component: "t".into(),
            topic: Topic::new("t"), payload: EnvelopePayload::Event { name: "t".into(), body: serde_json::json!({}) },
            tenant_id: "default".into(), timestamp: "0".into(), sender_id: "ghost".into(), signature: vec![],
        };
        handle.publish(Topic::new("t"), env, &key).unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(handle.dead_letter_count(), 1);
        bus.shutdown().await;
    }
}
