use pyo3::prelude::*;
use pyo3::types::{PyAny, PyModule};
use std::sync::Arc;
use std::sync::Mutex;
use tokio::runtime::Runtime;
use uuid::Uuid;
use nlcl_core::message_bus::{
    MessageBus, MessageBusConfig, BusHandle, Envelope, EnvelopePayload, Topic,
    Layer, signing,
};
use crate::py_json::{to_json, from_json};

#[pyclass]
pub struct PyMessageBus {
    runtime: Arc<Runtime>,
    handle: Option<BusHandle>,
    signing_key: signing::SigningKey,
    worker: Arc<Mutex<Option<tokio::task::JoinHandle<()>>>>,
}

impl PyMessageBus {
    fn handle(&self) -> PyResult<&BusHandle> {
        self.handle.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("bus not started"))
    }

    fn envelope(&self, topic: &str, payload: EnvelopePayload) -> Envelope {
        Envelope {
            event_id: Uuid::new_v4(),
            trace_id: Uuid::new_v4(),
            span_id: Uuid::new_v4(),
            parent_span_id: None,
            layer: Layer::Kernel,
            component: "python".into(),
            topic: Topic::new(topic),
            payload,
            tenant_id: "default".into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            sender_id: "python".into(),
            signature: vec![],
        }
    }
}

#[pymethods]
impl PyMessageBus {
    #[new]
    fn new() -> PyResult<Self> {
        let rt = Runtime::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            runtime: Arc::new(rt),
            handle: None,
            signing_key: signing::generate_signing_key(),
            worker: Arc::new(Mutex::new(None)),
        })
    }

    /// Deterministic bus for tests: 32-byte seed hex.
    #[staticmethod]
    fn from_seed(seed_hex: String) -> PyResult<PyMessageBus> {
        let bytes = hex::decode(seed_hex.trim()).unwrap_or_default();
        if bytes.len() != 32 {
            return Err(pyo3::exceptions::PyValueError::new_err("seed hex must be 32 bytes"));
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&bytes);
        let key = signing::SigningKey::from_bytes(&seed);
        let rt = Runtime::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyMessageBus {
            runtime: Arc::new(rt),
            handle: None,
            signing_key: key,
            worker: Arc::new(Mutex::new(None)),
        })
    }

    fn start(&mut self) -> PyResult<()> {
        let (bus, handle) = self.runtime.block_on(MessageBus::start(MessageBusConfig::default()))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        // auto-register this sender so its own publishes verify
        handle.register_verifier("python", self.signing_key.verifying_key());
        *self.worker.lock().unwrap() = bus.into_worker();
        self.handle = Some(handle);
        Ok(())
    }

    fn shutdown(&mut self) -> PyResult<()> {
        if let Some(w) = self.worker.lock().unwrap().take() {
            self.runtime.spawn(async move { w.abort(); });
        }
        self.handle = None;
        Ok(())
    }

    fn verifying_key_hex(&self) -> String {
        hex::encode(self.signing_key.verifying_key().to_bytes())
    }

    fn register_verifier(&self, sender_id: String, vk_hex: String) -> PyResult<()> {
        let bytes = hex::decode(vk_hex).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let arr: [u8; 32] = bytes.try_into()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("bad vk length"))?;
        let vk = signing::VerifyingKey::from_bytes(&arr)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if let Some(h) = &self.handle {
            h.register_verifier(sender_id, vk);
        }
        Ok(())
    }

    fn publish(&self, topic: String, payload: &Bound<'_, PyAny>, layer: String) -> PyResult<()> {
        let h = self.handle()?;
        let value = to_json(payload)?;
        let layer = Layer::from_name(&layer).unwrap_or(Layer::Kernel);
        let mut env = self.envelope(&topic, EnvelopePayload::Event { name: topic.clone(), body: value });
        env.layer = layer;
        h.publish(Topic::new(topic), env, &self.signing_key)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Publish a Request envelope and wait for the Response routed back by
    /// parent_span_id. Returns a dict {"ok": bool, "body": ...}.
    fn request(&self, topic: String, method: String, args: &Bound<'_, PyAny>, timeout_ms: u64) -> PyResult<PyObject> {
        let h = self.handle()?;
        let value = to_json(args)?;
        let request_id = Uuid::new_v4();
        let mut env = self.envelope(&topic, EnvelopePayload::Request { method, args: value });
        env.event_id = request_id;
        let key = self.signing_key.clone();
        let topic2 = Topic::new(topic);
        let dur = std::time::Duration::from_millis(timeout_ms.max(1));
        let res = self.runtime.block_on(async {
            tokio::time::timeout(dur, h.request_response(topic2, env, &key)).await
                .map_err(|_| nlcl_core::NlclError::MessageBus(format!("request timeout ({timeout_ms} ms)")))
                .and_then(|r| r)
        });
        match res {
            Ok(resp) => {
                let payload_json = match &resp.payload {
                    EnvelopePayload::Response { ok, body } => {
                        serde_json::json!({"ok": ok, "body": body})
                    }
                    EnvelopePayload::Failure { reason } => {
                        serde_json::json!({"ok": false, "body": reason})
                    }
                    other => {
                        serde_json::json!({"ok": false, "body": format!("{other:?}")})
                    }
                };
                Python::with_gil(|py| Ok(from_json(py, &payload_json)))
            }
            Err(e) => Err(pyo3::exceptions::PyRuntimeError::new_err(e.to_string())),
        }
    }

    fn subscribe(&self, topic: String) -> PyResult<PyBusSubscription> {
        let h = self.handle()?;
        let rx = h.subscribe(Topic::new(topic));
        Ok(PyBusSubscription { rx: Arc::new(Mutex::new(rx)) })
    }

    fn dead_letter_count(&self) -> PyResult<usize> {
        Ok(self.handle()?.dead_letter_count())
    }

    fn dead_letter_reasons(&self) -> PyResult<Vec<String>> {
        Ok(self.handle()?.dead_letter_reasons())
    }

    fn topics(&self) -> PyResult<Vec<String>> {
        Ok(self.handle()?.topics())
    }
}

/// A subscription on one topic. recv() blocks until an envelope arrives (or None).
#[pyclass]
pub struct PyBusSubscription {
    rx: Arc<Mutex<tokio::sync::broadcast::Receiver<Envelope>>>,
}

#[pymethods]
impl PyBusSubscription {
    /// Non-blocking receive: an event dict, or None if nothing is pending.
    fn try_recv(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let got = py.allow_threads(|| {
            let mut rx = self.rx.lock().unwrap();
            rx.try_recv().ok()
        });
        match got {
            Some(env) => {
                let payload = match &env.payload {
                    EnvelopePayload::Event { name, body } => serde_json::json!({"kind": "event", "name": name, "body": body}),
                    EnvelopePayload::Request { method, args } => serde_json::json!({"kind": "request", "method": method, "args": args}),
                    EnvelopePayload::Response { ok, body } => serde_json::json!({"kind": "response", "ok": ok, "body": body}),
                    EnvelopePayload::Failure { reason } => serde_json::json!({"kind": "failure", "reason": reason}),
                    EnvelopePayload::Debug { event_type, body } => serde_json::json!({"kind": "debug", "event_type": event_type, "body": body}),
                };
                let record = serde_json::json!({
                    "event_id": env.event_id.to_string(),
                    "topic": env.topic.as_str(),
                    "sender_id": env.sender_id,
                    "layer": env.layer.name(),
                    "component": env.component,
                    "payload": payload,
                });
                Ok(Some(from_json(py, &record)))
            }
            None => Ok(None),
        }
    }

    fn recv(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let got = py.allow_threads(|| {
            let mut rx = self.rx.lock().unwrap();
            rx.blocking_recv().ok()
        });
        match got {
            Some(env) => {
                let payload = match &env.payload {
                    EnvelopePayload::Event { name, body } => serde_json::json!({"kind": "event", "name": name, "body": body}),
                    EnvelopePayload::Request { method, args } => serde_json::json!({"kind": "request", "method": method, "args": args}),
                    EnvelopePayload::Response { ok, body } => serde_json::json!({"kind": "response", "ok": ok, "body": body}),
                    EnvelopePayload::Failure { reason } => serde_json::json!({"kind": "failure", "reason": reason}),
                    EnvelopePayload::Debug { event_type, body } => serde_json::json!({"kind": "debug", "event_type": event_type, "body": body}),
                };
                let record = serde_json::json!({
                    "event_id": env.event_id.to_string(),
                    "topic": env.topic.as_str(),
                    "sender_id": env.sender_id,
                    "layer": env.layer.name(),
                    "component": env.component,
                    "payload": payload,
                });
                Ok(Some(from_json(py, &record)))
            }
            None => Ok(None),
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMessageBus>()?;
    m.add_class::<PyBusSubscription>()?;
    Ok(())
}
