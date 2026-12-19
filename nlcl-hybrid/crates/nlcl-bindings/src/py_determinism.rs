use pyo3::prelude::*;
use pyo3::types::PyModule;
use nlcl_core::determinism::sentinel::DeterminismSentinel;
use crate::py_json::from_json;

/// Five-seed determinism sentinel: runs a Python callable for each seed and
/// checks the returned canonical hash is identical across all seeds.
#[pyclass]
pub struct DeterminismSentinelPy;

#[pymethods]
impl DeterminismSentinelPy {
    /// check(callback) — callback(seed:int) -> str. Returns a report dict:
    /// {seeds_checked, identical, divergent_seeds, canonical_hash}
    #[staticmethod]
    fn check(callback: PyObject) -> PyResult<PyObject> {
        let sentinel = DeterminismSentinel::new();
        let report = sentinel.check(|seed| {
            Python::with_gil(|py| {
                match callback.call(py, (seed,), None) {
                    Ok(r) => r.extract::<String>(py).unwrap_or_default(),
                    Err(_) => String::new(),
                }
            })
        });
        Python::with_gil(|py| {
            Ok(from_json(py, &serde_json::to_value(&report).unwrap_or_default()))
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DeterminismSentinelPy>()?;
    Ok(())
}
