use serde::{Deserialize, Serialize};
use super::buffer::TensorBuffer;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferTransition {
    pub transition: Vec<f32>, // flattened E×E matrix
    pub e: usize,
    pub spectral_norm_clip: f32,
}

impl BufferTransition {
    pub fn identity(e: usize) -> Self {
        let mut t = vec![0.0; e * e];
        for i in 0..e { t[i * e + i] = 1.0; }
        Self { transition: t, e, spectral_norm_clip: 1.0 }
    }

    #[inline]
    fn m(&self, r: usize, c: usize) -> f32 {
        self.transition[r * self.e + c]
    }

    pub fn step(&self, prev: &TensorBuffer, new_tokens: &TensorBuffer) -> Result<TensorBuffer> {
        if prev.shape != new_tokens.shape {
            return Err(NlclError::TensorBuffer(format!(
                "shape mismatch prev {:?} vs new {:?}", prev.shape, new_tokens.shape)));
        }
        if prev.shape.2 != self.e {
            return Err(NlclError::TensorBuffer(format!(
                "entity dim {} != transition dim {}", prev.shape.2, self.e)));
        }
        let (ds, dm, e) = prev.shape;
        let mut out = vec![0.0f32; ds * dm * e];
        // Contract: B_t[i,j,k] = relu(sum_m prev[i,j,m] * T[m,k] + new[i,j,k])
        for i in 0..ds {
            for j in 0..dm {
                for k in 0..e {
                    let mut acc = 0.0f32;
                    for m in 0..e {
                        acc += prev.data[prev.idx(i, j, m)] * self.m(m, k);
                    }
                    acc += new_tokens.data[new_tokens.idx(i, j, k)];
                    out[i * dm * e + j * e + k] = acc.max(0.0);
                }
            }
        }
        Ok(TensorBuffer { data: out, shape: (ds, dm, e) })
    }

    /// Largest singular value via power iteration on T^T T (deterministic:
    /// fixed start vector, fixed 64 iterations, no RNG).
    pub fn sigma_max(&self) -> f64 {
        let e = self.e;
        if e == 0 { return 0.0; }
        let mut v = vec![1.0f64; e]; // deterministic start
        let norm: f64 = v.iter().map(|x| x.abs()).sum::<f64>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() { *x /= norm; }
        }
        let mut sigma = 0.0f64;
        for _ in 0..64 {
            // w = T^T T v
            let mut w = vec![0.0f64; e];
            for (r, wr) in w.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (c, vc) in v.iter().enumerate() {
                    // (T^T T)[r][c] = sum_k T[k][r]*T[k][c]
                    let mut s = 0.0;
                    for k in 0..e {
                        s += self.m(k, r) as f64 * self.m(k, c) as f64;
                    }
                    acc += s * vc;
                }
                *wr = acc;
            }
            let n: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n == 0.0 { break; }
            sigma = n.sqrt();
            for i in 0..e { v[i] = w[i] / n; }
        }
        sigma
    }

    /// Project onto the set of contractions: scale the matrix so that its
    /// spectral norm is <= spectral_norm_clip. (Scaling is the standard
    /// projection onto a spectral-norm ball; the power iteration above
    /// replaces the blueprint's ndarray-linalg SVD, which would need LAPACK.)
    pub fn project_contraction(&self) -> Self {
        let sigma = self.sigma_max();
        let clip = self.spectral_norm_clip as f64;
        let scale = if sigma > 0.0 && clip / sigma < 1.0 {
            (clip / sigma) as f32
        } else {
            1.0
        };
        Self {
            transition: self.transition.iter().map(|x| *x * scale).collect(),
            e: self.e,
            spectral_norm_clip: self.spectral_norm_clip,
        }
    }
}
