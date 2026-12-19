use pyo3::prelude::*;
use pyo3::types::PyModule;
use numpy::PyArrayMethods;
use nlcl_core::tensor_buffer::buffer::TensorBuffer;
use nlcl_core::tensor_buffer::transition::BufferTransition;
use nlcl_core::tensor_buffer::dlpack::DLPackCapsule;

/// Rank-3 float32 tensor buffer (syntactic × semantic × entity).
#[pyclass]
#[derive(Clone)]
pub struct PyTensorBuffer {
    pub buf: TensorBuffer,
}

#[pymethods]
impl PyTensorBuffer {
    #[new]
    fn new(ds: usize, dm: usize, e: usize) -> Self {
        Self { buf: TensorBuffer::new(ds, dm, e) }
    }

    /// from a numpy float32 array of shape (ds, dm, e)
    #[staticmethod]
    fn from_numpy(array: &Bound<'_, numpy::PyArray3<f32>>) -> PyResult<Self> {
        let dims = array.dims();
        let data = array.to_vec()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("non-contiguous array"))?;
        let buf = TensorBuffer::from_vec(data, (dims[0], dims[1], dims[2]))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { buf })
    }

    /// to a new numpy float32 array
    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray3<f32>> {
        let arr = numpy::ndarray::Array3::from_shape_vec(self.buf.shape, self.buf.data.clone())
            .expect("shape mismatch");
        numpy::PyArray3::from_owned_array(py, arr)
    }

    #[pyo3(signature = (i, j, k))]
    fn get(&self, i: usize, j: usize, k: usize) -> PyResult<f32> {
        self.buf.get(i, j, k).map_err(|e| pyo3::exceptions::PyIndexError::new_err(e.to_string()))
    }

    #[pyo3(signature = (i, j, k, v))]
    fn set(&mut self, i: usize, j: usize, k: usize, v: f32) -> PyResult<()> {
        self.buf.set(i, j, k, v).map_err(|e| pyo3::exceptions::PyIndexError::new_err(e.to_string()))
    }

    fn shape(&self) -> (usize, usize, usize) {
        self.buf.shape
    }

    fn frobenius_norm(&self) -> f64 {
        self.buf.frobenius_norm()
    }

    /// DLPack-style capsule bytes (magic + shape + little-endian f32 data).
    fn to_dlpack_bytes(&self) -> Vec<u8> {
        DLPackCapsule::from_tensor(&self.buf).to_bytes()
    }

    /// blake3 digest of the capsule bytes (content addressing).
    fn dlpack_digest(&self) -> String {
        DLPackCapsule::from_tensor(&self.buf).digest()
    }

    #[staticmethod]
    fn from_dlpack_bytes(bytes: Vec<u8>) -> PyResult<Self> {
        let cap = DLPackCapsule::from_bytes(&bytes)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let buf = cap.to_tensor().map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(Self { buf })
    }
}

/// Contraction transition T: E×E, applied to a buffer pair.
#[pyclass]
#[derive(Clone)]
pub struct PyBufferTransition {
    t: BufferTransition,
}

#[pymethods]
impl PyBufferTransition {
    /// new(matrix=[...E×E flat row-major...], identity_e=E, clip=1.0)
    #[staticmethod]
    #[pyo3(signature = (matrix=None, identity_e=None, clip=1.0))]
    fn new(matrix: Option<Vec<f32>>, identity_e: Option<usize>, clip: f32) -> PyResult<Self> {
        let t = if let Some(m) = matrix {
            let e = (m.len() as f64).sqrt().round() as usize;
            if e * e != m.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("matrix must be E×E (flat row-major)"));
            }
            BufferTransition { transition: m, e, spectral_norm_clip: clip }
        } else if let Some(e) = identity_e {
            let mut t = BufferTransition::identity(e);
            t.spectral_norm_clip = clip;
            t
        } else {
            return Err(pyo3::exceptions::PyValueError::new_err("pass either matrix or identity_e"));
        };
        Ok(Self { t })
    }

    fn e(&self) -> usize {
        self.t.e
    }

    /// B_t = relu(prev·T + new)
    fn step(&self, prev: &PyTensorBuffer, new: &PyTensorBuffer) -> PyResult<PyTensorBuffer> {
        let out = self.t.step(&prev.buf, &new.buf)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(PyTensorBuffer { buf: out })
    }

    fn sigma_max(&self) -> f64 {
        self.t.sigma_max()
    }

    /// Scale T so its spectral norm is <= clip (contraction projection).
    fn project_contraction(&self) -> PyResult<PyBufferTransition> {
        Ok(PyBufferTransition { t: self.t.project_contraction() })
    }

    fn matrix(&self) -> Vec<f32> {
        self.t.transition.clone()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensorBuffer>()?;
    m.add_class::<PyBufferTransition>()?;
    Ok(())
}
