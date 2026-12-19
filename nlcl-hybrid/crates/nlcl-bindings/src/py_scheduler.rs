use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::sync::Arc;
use uuid::Uuid;
use nlcl_core::scheduler::saga::{AgentExecutionGraph, SagaScheduler, WorkflowNode};
use nlcl_core::scheduler::raser::{RaserCheckpoint, RaserRuntime};
use crate::py_json::{to_json, from_json};
use tokio::runtime::Runtime;
/// Saga scheduler: deterministic topological order of the agent workflow graph.
#[pyclass]
pub struct PySagaScheduler {
    scheduler: SagaScheduler,
}

#[pymethods]
impl PySagaScheduler {
    #[new]
    fn new(max_parallel: usize) -> PyResult<Self> {
        Ok(Self { scheduler: SagaScheduler::new(max_parallel) })
    }

    /// nodes: list of dicts (node_id, agent_role, ...); edges: list of [from, to] index pairs.
    /// Returns the topological order as a list of node indices; raises on a cycle.
    #[staticmethod]
    fn topo_sort(nodes: PyObject, edges: PyObject) -> PyResult<Vec<usize>> {
        let nodes_json = Python::with_gil(|py| to_json(nodes.bind(py)))?;
        let edges_json = Python::with_gil(|py| to_json(edges.bind(py)))?;
        let mut ns: Vec<WorkflowNode> = Vec::new();
        for n in nodes_json.as_array().cloned().unwrap_or_default() {
            let node_id = n.get("node_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let agent_role = n.get("agent_role").and_then(|v| v.as_str()).unwrap_or("worker").to_string();
            ns.push(WorkflowNode {
                node_id: Uuid::parse_str(&node_id).unwrap_or_else(|_| Uuid::new_v4()),
                agent_role,
                cpu_cores: n.get("cpu_cores").and_then(|v| v.as_u64()).unwrap_or(1) as u32,
                memory_mb: n.get("memory_mb").and_then(|v| v.as_u64()).unwrap_or(128),
                expected_duration_s: n.get("expected_duration_s").and_then(|v| v.as_u64()).unwrap_or(1),
            });
        }
        let mut es: Vec<(usize, usize)> = Vec::new();
        for e in edges_json.as_array().cloned().unwrap_or_default() {
            let pair = e.as_array().cloned().unwrap_or_default();
            if pair.len() == 2 {
                if let (Some(a), Some(b)) = (pair[0].as_u64(), pair[1].as_u64()) {
                    es.push((a as usize, b as usize));
                }
            }
        }
        let graph = AgentExecutionGraph { workflow_id: Uuid::new_v4(), nodes: ns, edges: es };
        SagaScheduler::topo_sort(&graph)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    fn available(&self) -> usize {
        self.scheduler.available()
    }

    fn try_acquire(&self) -> bool {
        self.scheduler.try_acquire().is_some()
    }
}

/// RASER checkpoint runtime (bincode checkpoints on disk).
#[pyclass]
pub struct PyRaserRuntime {
    rt: RaserRuntime,
    runtime: Arc<Runtime>,
}

#[pymethods]
impl PyRaserRuntime {
    #[new]
    fn new(dir: String, interval_secs: u64) -> PyResult<Self> {
        let rt = Runtime::new().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { rt: RaserRuntime::new(dir, interval_secs), runtime: Arc::new(rt) })
    }

    fn save(&self, checkpoint: PyObject) -> PyResult<String> {
        let cp_json = Python::with_gil(|py| to_json(checkpoint.bind(py)))?;
        let cp: RaserCheckpoint = serde_json::from_value(cp_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad checkpoint: {e}")))?;
        let path = self.runtime.block_on(async { self.rt.save(&cp).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(path.to_string_lossy().to_string())
    }

    fn load_latest(&self, agent_id: String) -> PyResult<Option<PyObject>> {
        let uuid = Uuid::parse_str(&agent_id)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let cp = self.runtime.block_on(async { self.rt.load_latest(&uuid).await })
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(cp.map(|c| Python::with_gil(|py| from_json(py, &serde_json::to_value(&c).unwrap_or_default()))))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySagaScheduler>()?;
    m.add_class::<PyRaserRuntime>()?;
    Ok(())
}
