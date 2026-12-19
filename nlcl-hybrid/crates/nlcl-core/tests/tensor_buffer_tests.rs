use nlcl_core::tensor_buffer::buffer::TensorBuffer;
use nlcl_core::tensor_buffer::transition::BufferTransition;
use nlcl_core::tensor_buffer::dlpack::DLPackCapsule;

#[test]
fn buffer_get_set_and_bounds() {
    let mut b = TensorBuffer::new(2, 2, 3);
    b.set(0, 1, 2, 7.5).unwrap();
    assert_eq!(b.get(0, 1, 2).unwrap(), 7.5);
    assert!(b.get(5, 0, 0).is_err());
    assert!(b.set(0, 0, 9, 1.0).is_err());
}

#[test]
fn identity_transition_preserves_relu_of_input() {
    let mut prev = TensorBuffer::new(1, 1, 2);
    prev.set(0, 0, 0, -3.0).unwrap();
    prev.set(0, 0, 1, 4.0).unwrap();
    let mut new = TensorBuffer::new(1, 1, 2);
    new.set(0, 0, 0, 1.0).unwrap();
    new.set(0, 0, 1, 1.0).unwrap();
    let t = BufferTransition::identity(2);
    let out = t.step(&prev, &new).unwrap();
    // relu(prev + new): (-3+1)->0, (4+1)->5
    assert_eq!(out.get(0, 0, 0).unwrap(), 0.0);
    assert_eq!(out.get(0, 0, 1).unwrap(), 5.0);
}

#[test]
fn contraction_projection_scales_sigma_max() {
    // T = 3 * I: sigma_max = 3 > clip 1 -> after projection sigma_max <= 1
    let t = BufferTransition { transition: vec![3.0, 0.0, 0.0, 3.0], e: 2, spectral_norm_clip: 1.0 };
    assert!((t.sigma_max() - 3.0).abs() < 1e-6, "sigma_max of 3I is 3, got {}", t.sigma_max());
    let p = t.project_contraction();
    let s = p.sigma_max();
    assert!(s <= 1.0 + 1e-4, "projected spectral norm must be <= 1, got {s}");
    // the identity is already a contraction: unchanged
    let id = BufferTransition::identity(2);
    let p2 = id.project_contraction();
    assert!((p2.sigma_max() - 1.0).abs() < 1e-6);
}

#[test]
fn dlpack_capsule_roundtrip() {
    let mut b = TensorBuffer::new(2, 1, 3);
    for i in 0..6 {
        b.set(if i < 3 { 0 } else { 1 }, 0, i % 3, i as f32 + 0.5).unwrap();
    }
    let cap = DLPackCapsule::from_tensor(&b);
    let bytes = cap.to_bytes();
    let cap2 = DLPackCapsule::from_bytes(&bytes).unwrap();
    assert_eq!(cap, cap2);
    assert_eq!(cap2.digest(), cap.digest());
    let back = cap2.to_tensor().unwrap();
    assert_eq!(back.get(1, 0, 2).unwrap(), 5.5);
    // garbage is refused
    assert!(DLPackCapsule::from_bytes(&[1u8, 2, 3]).is_err());
}

#[test]
fn frobenius_norm() {
    let mut b = TensorBuffer::new(1, 1, 2);
    b.set(0, 0, 0, 3.0).unwrap();
    b.set(0, 0, 1, 4.0).unwrap();
    assert_eq!(b.frobenius_norm(), 5.0);
}
