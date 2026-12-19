use pyo3::prelude::*;

mod py_json;
mod py_message_bus;
mod py_state_store;
mod py_audit_chain;
mod py_gate_service;
mod py_quorum;
mod py_scheduler;
mod py_registry;
mod py_tensor_buffer;
mod py_determinism;
mod py_debug_bus;

#[pymodule]
fn nlcl_rust(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_message_bus::register(m)?;
    py_state_store::register(m)?;
    py_audit_chain::register(m)?;
    py_gate_service::register(m)?;
    py_quorum::register(m)?;
    py_scheduler::register(m)?;
    py_registry::register(m)?;
    py_tensor_buffer::register(m)?;
    py_determinism::register(m)?;
    py_debug_bus::register(m)?;
    Ok(())
}
