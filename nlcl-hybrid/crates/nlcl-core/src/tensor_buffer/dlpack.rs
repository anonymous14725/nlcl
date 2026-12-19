//! Pure-Rust DLPack-style capsule: a self-describing byte container for a
//! rank-3 float32 tensor that can cross the Rust/Python boundary without
//! numpy (the numpy import/export lives in the PyO3 bindings crate).
//!
//! Layout (little endian):
//!   [ 8 bytes magic "NLCLDLPA" ][ u32 version ][ u32 ds ][ u32 dm ][ u32 e ][ f32 * ds*dm*e ]
//!
//! The capsule is content-addressed by blake3 for integrity checks.

use serde::{Deserialize, Serialize};
use crate::error::{NlclError, Result};
use super::buffer::TensorBuffer;

pub const DLPACK_MAGIC: &[u8; 8] = b"NLCLDLPA";
pub const DLPACK_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DLPackCapsule {
    pub version: u32,
    pub shape: (u32, u32, u32),
    pub data: Vec<f32>,
}

impl DLPackCapsule {
    pub fn from_tensor(buf: &TensorBuffer) -> Self {
        Self {
            version: DLPACK_VERSION,
            shape: (buf.shape.0 as u32, buf.shape.1 as u32, buf.shape.2 as u32),
            data: buf.data.clone(),
        }
    }

    pub fn to_tensor(&self) -> Result<TensorBuffer> {
        TensorBuffer::from_vec(
            self.data.clone(),
            (self.shape.0 as usize, self.shape.1 as usize, self.shape.2 as usize),
        )
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + self.data.len() * 4);
        out.extend_from_slice(DLPACK_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.shape.0.to_le_bytes());
        out.extend_from_slice(&self.shape.1.to_le_bytes());
        out.extend_from_slice(&self.shape.2.to_le_bytes());
        for x in &self.data {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 24 || &bytes[0..8] != DLPACK_MAGIC {
            return Err(NlclError::TensorBuffer("bad DLPack capsule magic".into()));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let ds = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let dm = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let e = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let n = ds as usize * dm as usize * e as usize;
        if bytes.len() != 24 + n * 4 {
            return Err(NlclError::TensorBuffer("bad DLPack capsule length".into()));
        }
        let mut data = Vec::with_capacity(n);
        for chunk in bytes[24..].chunks_exact(4) {
            data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(Self { version, shape: (ds, dm, e), data })
    }

    pub fn digest(&self) -> String {
        let bytes = self.to_bytes();
        hex::encode(blake3::hash(&bytes).as_bytes())
    }
}
