//! Python ↔ JSON bridging helpers shared by all binding modules.
//! Python dicts/lists/str/num/bool/None convert to serde_json::Value and back.

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyFloat, PyList, PyString, PyTuple};
use serde_json::{Map, Number, Value};

pub fn to_json(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    if v.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(s) = v.downcast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_string()));
    }
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    if let Ok(f) = v.extract::<f64>() {
        if f.is_finite() {
            if let Some(n) = Number::from_f64(f) {
                return Ok(Value::Number(n));
            }
        }
        return Ok(Value::Null);
    }
    let _ = v.downcast::<PyFloat>().map(|_| ());
    if let Ok(d) = v.downcast::<PyDict>() {
        let mut m = Map::new();
        for (k, val) in d.iter() {
            let key = if let Ok(s) = k.downcast::<PyString>() {
                s.to_str()?.to_string()
            } else {
                k.str()?.to_string()
            };
            m.insert(key, to_json(&val)?);
        }
        return Ok(Value::Object(m));
    }
    if let Ok(l) = v.downcast::<PyList>() {
        let mut arr = Vec::with_capacity(l.len());
        for item in l.iter() {
            arr.push(to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(t) = v.downcast::<PyTuple>() {
        let mut arr = Vec::with_capacity(t.len());
        for item in t.iter() {
            arr.push(to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    Ok(Value::String(v.str()?.to_string()))
}

pub fn from_json(py: Python<'_>, v: &Value) -> PyObject {
    // pyo3 0.25: primitives implement IntoPyObject (Result-based); the old
    // ToPyObject::to_object is gone. Infallible conversions collapse here.
    fn any<'py, T>(py: Python<'py>, v: T) -> PyObject
    where T: pyo3::conversion::IntoPyObjectExt<'py> {
        match v.into_py_any(py) {
            Ok(o) => o.into(),
            Err(_) => py.None(),
        }
    }
    match v {
        Value::Null => py.None(),
        Value::Bool(b) => any(py, *b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                any(py, i)
            } else {
                any(py, n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => any(py, s.as_str()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                let _ = list.append(from_json(py, item));
            }
            list.into_any().unbind()
        }
        Value::Object(m) => {
            let d = PyDict::new(py);
            for (k, val) in m {
                let _ = d.set_item(k, from_json(py, val));
            }
            d.into_any().unbind()
        }
    }
}
