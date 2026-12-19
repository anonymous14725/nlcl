//! The NLCL hybrid core.
//!
//! `#![forbid(unsafe_code)]` — the whole crate is safe Rust: the L1
//! safety-kernel mirror (and the audit chain that anchors it) runs with
//! no unsafe blocks anywhere, a claim the CI verifies verbatim.

#![forbid(unsafe_code)]

pub mod error;
pub mod message_bus;
pub mod state_store;
pub mod audit_chain;
pub mod gate_service;
pub mod quorum;
pub mod scheduler;
pub mod registry;
pub mod tensor_buffer;
pub mod determinism;
pub mod debug_bus;
pub mod safety_kernel;

pub use error::{NlclError, Result};
