use pyo3::prelude::*;
use pyo3::types::PyModule;
use uuid::Uuid;
use nlcl_core::registry::consistent_hash::{CapabilityEntry, ServiceRegistry};
use crate::py_json::{to_json, from_json};

/// Health-aware service registry with a consistent-hash ring.
#[pyclass]
pub struct PyServiceRegistry {
    registry: std::sync::Arc<ServiceRegistry>,
}

#[pymethods]
impl PyServiceRegistry {
    #[new]
    fn new() -> Self {
        Self { registry: ServiceRegistry::new() }
    }

    fn register(&self, entry: PyObject) -> PyResult<()> {
        let v = Python::with_gil(|py| to_json(entry.bind(py)))?;
        let e: CapabilityEntry = serde_json::from_value(v)
            .map_err(|er| pyo3::exceptions::PyValueError::new_err(format!("bad entry: {er}")))?;
        self.registry.register(e);
        Ok(())
    }

    fn unregister(&self, agent_id: String) -> PyResult<()> {
        let u = Uuid::parse_str(&agent_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        self.registry.unregister(&u);
        Ok(())
    }

    fn lookup(&self, capability: String, tenant: String) -> PyResult<PyObject> {
        let e = self.registry.lookup(&capability, &tenant)
            .map_err(|er| pyo3::exceptions::PyLookupError::new_err(er.to_string()))?;
        Python::with_gil(|py| Ok(from_json(py, &serde_json::to_value(&e).unwrap_or_default())))
    }

    fn lookup_ring(&self, key: String) -> Option<PyObject> {
        self.registry.lookup_ring(&key).map(|(cap, aid)| {
            Python::with_gil(|py| {
                let d = pyo3::types::PyDict::new(py);
                let _ = d.set_item("capability", cap);
                let _ = d.set_item("agent_id", aid.to_string());
                d.into_any().unbind()
            })
        })
    }

    fn mark_unhealthy(&self, agent_id: String) -> PyResult<()> {
        let u = Uuid::parse_str(&agent_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        self.registry.mark_unhealthy(&u);
        Ok(())
    }

    fn capabilities(&self) -> Vec<String> {
        self.registry.capabilities()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyServiceRegistry>()?;
    Ok(())
}
