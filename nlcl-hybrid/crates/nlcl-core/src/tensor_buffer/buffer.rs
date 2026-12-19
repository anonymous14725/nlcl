use serde::{Deserialize, Serialize};
use crate::error::{NlclError, Result};

/// Rank-3 buffer tensor: syntactic × semantic × entity.
/// (No ndarray dependency: index math is direct and deterministic.)
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TensorBuffer {
    pub data: Vec<f32>,
    pub shape: (usize, usize, usize), // (Ds, Dm, E)
}

impl TensorBuffer {
    pub fn new(ds: usize, dm: usize, e: usize) -> Self {
        Self { data: vec![0.0; ds * dm * e], shape: (ds, dm, e) }
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        let (_, dm, e) = self.shape;
        i * dm * e + j * e + k
    }

    pub fn get(&self, i: usize, j: usize, k: usize) -> Result<f32> {
        let (ds, dm, e) = self.shape;
        if i >= ds || j >= dm || k >= e {
            return Err(NlclError::TensorBuffer(format!("index ({i},{j},{k}) out of bounds {0:?}", self.shape)));
        }
        Ok(self.data[self.idx(i, j, k)])
    }

    pub fn set(&mut self, i: usize, j: usize, k: usize, v: f32) -> Result<()> {
        let (ds, dm, e) = self.shape;
        if i >= ds || j >= dm || k >= e {
            return Err(NlclError::TensorBuffer(format!("index ({i},{j},{k}) out of bounds {0:?}", self.shape)));
        }
        let at = self.idx(i, j, k);
        self.data[at] = v;
        Ok(())
    }

    /// Frobenius norm (used by the G2 model-integrity gate).
    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt()
    }

    pub fn from_vec(data: Vec<f32>, shape: (usize, usize, usize)) -> Result<Self> {
        if data.len() != shape.0 * shape.1 * shape.2 {
            return Err(NlclError::TensorBuffer(format!(
                "data len {} does not match shape {:?}", data.len(), shape)));
        }
        Ok(Self { data, shape })
    }

    pub fn zeros_like(&self) -> Self {
        Self::new(self.shape.0, self.shape.1, self.shape.2)
    }
}
