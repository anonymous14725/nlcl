use pyo3::prelude::*;
use pyo3::types::PyModule;
use nlcl_core::gate_service::g1_g4::{G1G4, GateContext};
use nlcl_core::gate_service::lg1_lg4::{LG1LG4, LanguageGateContext};
use nlcl_core::gate_service::verdict::GateVerdict;
use crate::py_json::{from_json};

fn verdict_to_dict(py: Python<'_>, v: &GateVerdict) -> PyObject {
    let j = serde_json::to_value(v).unwrap_or_default();
    from_json(py, &j)
}

/// G1–G4 governance gates (Rust, deterministic, auditable).
#[pyclass]
pub struct GateServiceG1G4;

#[pymethods]
impl GateServiceG1G4 {
    /// Evaluate all four gates. `replay_fn` is a Python callable taking the
    /// opaque anchor handle (str) and returning bool.
    #[staticmethod]
    fn evaluate(ctx: PyObject, replay_fn: PyObject) -> PyResult<PyObject> {
        let ctx_json = Python::with_gil(|py| crate::py_json::to_json(ctx.bind(py)))?;
        let mut base = serde_json::to_value(GateContext::default())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if let (Some(u), Some(b)) = (ctx_json.as_object(), base.as_object_mut()) {
            for (k, v) in u { b.insert(k.clone(), v.clone()); }
        }
        let ctx: GateContext = serde_json::from_value(base)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad GateContext: {e}")))?;
        let verdicts = G1G4::evaluate(&ctx, |h: &str| {
            Python::with_gil(|py| {
                match replay_fn.call(py, (h.to_string(),), None) {
                    Ok(r) => r.extract::<bool>(py).unwrap_or(false),
                    Err(_) => false,
                }
            })
        });
        Python::with_gil(|py| {
            let list = pyo3::types::PyList::empty(py);
            for v in &verdicts {
                let _ = list.append(verdict_to_dict(py, v));
            }
            Ok(list.into_any().unbind())
        })
    }
}

/// LG1–LG4 language gates (Rust).
#[pyclass]
pub struct GateServiceLG1LG4;

#[pymethods]
impl GateServiceLG1LG4 {
    #[staticmethod]
    fn evaluate(ctx: PyObject) -> PyResult<PyObject> {
        let ctx_json = Python::with_gil(|py| crate::py_json::to_json(ctx.bind(py)))?;
        let mut base = serde_json::to_value(LanguageGateContext::default())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if let (Some(u), Some(b)) = (ctx_json.as_object(), base.as_object_mut()) {
            for (k, v) in u { b.insert(k.clone(), v.clone()); }
        }
        let ctx: LanguageGateContext = serde_json::from_value(base)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("bad LanguageGateContext: {e}")))?;
        let verdicts = LG1LG4::evaluate(&ctx);
        Python::with_gil(|py| {
            let list = pyo3::types::PyList::empty(py);
            for v in &verdicts {
                let _ = list.append(verdict_to_dict(py, v));
            }
            Ok(list.into_any().unbind())
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GateServiceG1G4>()?;
    m.add_class::<GateServiceLG1LG4>()?;
    Ok(())
}
