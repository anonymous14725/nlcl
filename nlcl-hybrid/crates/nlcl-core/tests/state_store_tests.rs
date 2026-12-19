use nlcl_core::state_store::stream::StateStore;
use nlcl_core::state_store::snapshot::{Snapshot, SnapshotManager};
use nlcl_core::state_store::migration::{MigrationRequest, migrate};
use uuid::Uuid;

#[tokio::test]
async fn append_read_roundtrip() {
    let dir = std::env::temp_dir().join(format!("nlcl_state_{}", Uuid::new_v4()));
    let store = StateStore::new(&dir);
    let agent = Uuid::new_v4();
    let stream = store.open_stream(agent, "tenant1".into()).await.unwrap();
    for i in 0..5 {
        stream.append(format!("state-{i}").into_bytes()).await.unwrap();
    }
    // reopen (fresh store) and read back
    let store2 = StateStore::new(&dir);
    let stream2 = store2.open_stream(agent, "tenant1".into()).await.unwrap();
    let entries = stream2.read_all().await.unwrap();
    assert_eq!(entries.len(), 5);
    assert_eq!(entries[0].payload, b"state-0");
    assert_eq!(entries[4].seq, 4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn corruption_detected() {
    let dir = std::env::temp_dir().join(format!("nlcl_state_{}", Uuid::new_v4()));
    let store = StateStore::new(&dir);
    let agent = Uuid::new_v4();
    let stream = store.open_stream(agent, "t".into()).await.unwrap();
    stream.append(b"hello".to_vec()).await.unwrap();
    // tamper with the payload on disk: the payload is stored base64, so
    // "hello" = "aGVsbG8=" becomes "aGVsbDA=" ("hell0") — same length, wrong content hash
    let path = dir.join("t").join(format!("{agent}.jsonl"));
    let raw = std::fs::read_to_string(&path).unwrap();
    assert!(raw.contains("aGVsbG8="), "expected the base64 payload in the record, got: {raw}");
    let tampered = raw.replace("aGVsbG8=", "aGVsbDA=");
    std::fs::write(&path, tampered).unwrap();
    let store2 = StateStore::new(&dir);
    let stream2 = store2.open_stream(agent, "t".into()).await.unwrap();
    let err = stream2.read_all().await;
    assert!(err.is_err(), "corruption must be detected by content hash mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn snapshot_save_load() {
    let dir = std::env::temp_dir().join(format!("nlcl_snap_{}", Uuid::new_v4()));
    let mgr = SnapshotManager::new(&dir);
    let agent = Uuid::new_v4();
    let snap = Snapshot {
        agent_id: agent,
        seq: 7,
        content_hash: "abc".into(),
        state: serde_json::json!({"entities": {"knight": {"health": 20}}}),
        created_at: "2026-12-13T00:00:00Z".into(),
    };
    mgr.save(&snap).await.unwrap();
    let loaded = mgr.load(&agent).await.unwrap().unwrap();
    assert_eq!(loaded.seq, 7);
    assert_eq!(loaded.state["entities"]["knight"]["health"], 20);
    // a newer snapshot wins
    let snap2 = Snapshot { seq: 9, ..snap.clone() };
    mgr.save(&snap2).await.unwrap();
    let latest = mgr.load(&agent).await.unwrap().unwrap();
    assert_eq!(latest.seq, 9);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn migration_digest_verification() {
    let req = MigrationRequest {
        agent_id: Uuid::new_v4(),
        from_node: "a".into(),
        to_node: "b".into(),
        snapshot_seq: 1,
        verification_hash: "deadbeef".into(),
    };
    // wrong digest -> refused
    let r = migrate(&req, |_a, _s| vec![1u8, 2, 3], |_n, _b| Ok(()), |_b, _h| true).await;
    assert!(r.is_err());
    // correct digest -> transferred and verified
    use sha2::Digest;
    let bytes = vec![1u8, 2, 3];
    let mut hasher = sha2::Sha256::new();
    hasher.update(&bytes);
    let digest = hex::encode(hasher.finalize());
    let req_ok = MigrationRequest { verification_hash: digest, ..req };
    let transferred: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let r = migrate(&req_ok,
        |_a, _s| bytes.clone(),
        |_n, _b| { transferred.store(true, std::sync::atomic::Ordering::SeqCst); Ok(()) },
        |b, h| hex::encode(sha2::Sha256::digest(b)) == *h).await;
    assert!(r.is_ok());
    assert!(transferred.load(std::sync::atomic::Ordering::SeqCst));
}
