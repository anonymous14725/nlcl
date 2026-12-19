use nlcl_core::determinism::sentinel::DeterminismSentinel;

#[test]
fn five_seed_pinning_identical() {
    let s = DeterminismSentinel::new();
    let r = s.check(|seed| {
        // the parse result must NOT depend on the hash seed; simulate a
        // deterministic canonical hash
        let _ = seed;
        format!("{:x}", blake3_like(b"canonical-ir"))
    });
    assert!(r.identical);
    assert_eq!(r.seeds_checked, 5);
    assert!(r.divergent_seeds.is_empty());
    assert!(!r.canonical_hash.is_empty());
}

#[test]
fn divergence_detected() {
    let s = DeterminismSentinel::new();
    let r = s.check(|seed| {
        // a parse whose output DOES depend on the seed (the bug we hunt)
        format!("{:x}", blake3_like(format!("seed-dependent-{seed}").as_bytes()))
    });
    assert!(!r.identical);
    assert_eq!(r.divergent_seeds.len(), 4);
}

fn blake3_like(b: &[u8]) -> u64 {
    // a stable stand-in for a canonical hash (stable across processes)
    let h = blake3::hash(b);
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap())
}
