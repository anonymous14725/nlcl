use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::sync::Arc;
use uuid::Uuid;
use nlcl_core::state_store::{StateStore, Stream, StreamEntry};
use nlcl_core::state_store::snapshot::{Snapshot, SnapshotManager};

#[pyclass]
pub struct PyStateStore {
    store: Arc<StateStore>,
    runtime: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl PyStateStore {
    #[new]
    fn new(base_dir: String) -> PyResult<Self> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            store: Arc::new(StateStore::new(base_dir)),
            runtime: Arc::new(rt),
        })
    }

    fn open_stream(&self, agent_id: String, tenant_id: String) -> PyResult<PyStream> {
        let uuid = Uuid::parse_str(&agent_id)
            .unwrap_or_else(|_| Uuid::new_v4());
        let stream = self.runtime.block_on(self.store.open_stream(uuid, tenant_id))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyStream { stream, runtime: self.runtime.clone() })
    }

    fn open_streams(&self) -> PyResult<Vec<String>> {
        Ok(self.store.open_streams().iter().map(|u| u.to_string()).collect())
    }

    fn close_stream(&self, agent_id: String) -> PyResult<()> {
        if let Ok(u) = Uuid::parse_str(&agent_id) {
            self.store.close_stream(&u);
        }
        Ok(())
    }
}

#[pyclass]
pub struct PyStream {
    stream: Arc<Stream>,
    runtime: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl PyStream {
    fn append(&self, payload: Vec<u8>) -> PyResult<PyObject> {
        let entry = self.runtime_append(payload)?;
        Python::with_gil(|py| {
            let d = pyo3::types::PyDict::new(py);
            let _ = d.set_item("seq", entry.seq);
            let _ = d.set_item("content_hash", hex::encode(entry.content_hash));
            Ok(d.into_any().unbind())
        })
    }

    fn read_all(&self) -> PyResult<PyObject> {
        let entries = self.runtime_read_all()?;
        Python::with_gil(|py| {
            let list = pyo3::types::PyList::empty(py);
            for e in entries {
                let d = pyo3::types::PyDict::new(py);
                let _ = d.set_item("seq", e.seq);
                let _ = d.set_item("content_hash", hex::encode(e.content_hash));
                let _ = d.set_item("payload", e.payload.clone());
                let _ = list.append(d.into_any().unbind());
            }
            Ok(list.into_any().unbind())
        })
    }
}

impl PyStream {
    fn runtime_append(&self, payload: Vec<u8>) -> pyo3::PyResult<StreamEntry> {
        self.runtime.block_on(async {
            self.stream.append(payload).await
        }).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn runtime_read_all(&self) -> pyo3::PyResult<Vec<StreamEntry>> {
        self.runtime.block_on(async {
            self.stream.read_all().await
        }).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass]
pub struct PySnapshotManager {
    mgr: SnapshotManager,
    runtime: Arc<tokio::runtime::Runtime>,
}

#[pymethods]
impl PySnapshotManager {
    #[new]
    fn new(dir: String) -> PyResult<Self> {
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { mgr: SnapshotManager::new(dir), runtime: Arc::new(rt) })
    }

    fn save(&self, snapshot: &Bound<'_, pyo3::types::PyDict>) -> PyResult<String> {
        let value = crate::py_json::to_json(snapshot)?;
        let snap: Snapshot = serde_json::from_value(value)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let path = self.runtime.block_on(async { self.mgr.save(&snap).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(path.to_string_lossy().to_string())
    }

    fn load(&self, agent_id: String) -> PyResult<Option<PyObject>> {
        let uuid = Uuid::parse_str(&agent_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let snap = self.runtime.block_on(async { self.mgr.load(&uuid).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(snap.map(|s| Python::with_gil(|py| crate::py_json::from_json(py, &serde_json::to_value(s).unwrap_or_default()))))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStateStore>()?;
    m.add_class::<PyStream>()?;
    m.add_class::<PySnapshotManager>()?;
    Ok(())
}
