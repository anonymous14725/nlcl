use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::sync::Arc;
use std::sync::Mutex;
use nlcl_core::debug_bus::trace::{DebugEvent, DebugTraceBus};
use nlcl_core::message_bus::envelope::Layer;
use uuid::Uuid;
use crate::py_json::{to_json, from_json};

/// UDA Debug Trace Bus: per (tenant, layer) broadcast channels of DebugEvents.
#[pyclass]
pub struct PyDebugBus {
    bus: Arc<DebugTraceBus>,
    layer_of: Layer,
}

#[pymethods]
impl PyDebugBus {
    #[new]
    fn new(buffer: usize) -> Self {
        Self { bus: DebugTraceBus::new(buffer.max(1)), layer_of: Layer::Kernel }
    }

    /// emit(event_dict) — keys: event_type, component, payload, layer,
    /// tenant_id, signed_by, trace_id/span_id/parent_span_id (optional).
    fn emit(&self, event: PyObject) -> PyResult<()> {
        let v = Python::with_gil(|py| to_json(event.bind(py)))?;
        let layer = v.get("layer").and_then(|l| l.as_str())
            .and_then(Layer::from_name)
            .unwrap_or(self.layer_of);
        let ev = DebugEvent {
            event_id: Uuid::new_v4(),
            trace_id: v.get("trace_id").and_then(|t| t.as_str())
                .and_then(|t| Uuid::parse_str(t).ok()).unwrap_or_else(Uuid::new_v4),
            span_id: Uuid::new_v4(),
            parent_span_id: None,
            layer,
            component: v.get("component").and_then(|c| c.as_str()).unwrap_or("unknown").to_string(),
            event_type: v.get("event_type").and_then(|c| c.as_str()).unwrap_or("info").to_string(),
            payload: v.get("payload").cloned().unwrap_or(serde_json::Value::Null),
            timestamp: chrono::Utc::now().to_rfc3339(),
            tenant_id: v.get("tenant_id").and_then(|c| c.as_str()).unwrap_or("default").to_string(),
            signed_by: v.get("signed_by").and_then(|c| c.as_str()).unwrap_or("debug_bus").to_string(),
        };
        self.bus.emit(ev);
        Ok(())
    }

    fn subscribe(&self, tenant: String, layer: String) -> PyResult<PyDebugSubscription> {
        let l = Layer::from_name(&layer)
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("unknown layer {layer}")))?;
        let rx = self.bus.subscribe(&tenant, l);
        Ok(PyDebugSubscription { rx: Arc::new(Mutex::new(rx)) })
    }

    fn channels(&self) -> Vec<String> {
        self.bus.channels()
    }
}

#[pyclass]
pub struct PyDebugSubscription {
    rx: Arc<Mutex<tokio::sync::broadcast::Receiver<DebugEvent>>>,
}

#[pymethods]
impl PyDebugSubscription {
    /// Non-blocking receive: an event dict, or None if nothing is pending.
    fn try_recv(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let got = py.allow_threads(|| {
            let mut rx = self.rx.lock().unwrap();
            rx.try_recv().ok()
        });
        match got {
            Some(ev) => {
                let j = serde_json::json!({
                    "event_id": ev.event_id.to_string(),
                    "layer": ev.layer.name(),
                    "component": ev.component,
                    "event_type": ev.event_type,
                    "payload": ev.payload,
                    "tenant_id": ev.tenant_id,
                    "timestamp": ev.timestamp,
                    "signed_by": ev.signed_by,
                });
                Ok(Some(from_json(py, &j)))
            }
            None => Ok(None),
        }
    }

    /// Blocking receive of the next debug event (dict), or None when the bus
    /// is closed/lagged.
    fn recv(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        let got = py.allow_threads(|| {
            let mut rx = self.rx.lock().unwrap();
            rx.blocking_recv().ok()
        });
        match got {
            Some(ev) => {
                let j = serde_json::json!({
                    "event_id": ev.event_id.to_string(),
                    "layer": ev.layer.name(),
                    "component": ev.component,
                    "event_type": ev.event_type,
                    "payload": ev.payload,
                    "tenant_id": ev.tenant_id,
                    "timestamp": ev.timestamp,
                    "signed_by": ev.signed_by,
                });
                Ok(Some(from_json(py, &j)))
            }
            None => Ok(None),
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDebugBus>()?;
    m.add_class::<PyDebugSubscription>()?;
    Ok(())
}
