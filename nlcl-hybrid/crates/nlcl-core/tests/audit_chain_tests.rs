use nlcl_core::audit_chain::verify::{AuditChain, AuditChainConfig, AuditRecord};
use nlcl_core::audit_chain::leaf::{AuditLeaf, AdmissionVerdict};
use nlcl_core::audit_chain::merkle::{MerkleTree, verify_proof};
use nlcl_core::message_bus::signing;

fn tmp_path() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("nlcl_audit_{}.jsonl", uuid::Uuid::new_v4()))
}

fn leaf(digest: &str, verdict: AdmissionVerdict) -> AuditLeaf {
    let mut l = AuditLeaf::default();
    l.candidate_digest = digest.into();
    l.verdict = verdict;
    l.admission_timestamp = "2026-12-13T00:00:00Z".into();
    l
}

async fn chain(path: &std::path::PathBuf) -> AuditChain {
    // deterministic key so a reopen can actually re-verify its own records
    let sk = signing::SigningKey::from_bytes(&[42u8; 32]);
    let cfg = AuditChainConfig {
        path: path.clone(),
        signing_key: sk.clone(),
        verifying_key: sk.verifying_key(),
    };
    AuditChain::open(cfg).await.unwrap()
}

#[tokio::test]
async fn append_replay_and_merklke_proofs() {
    let path = tmp_path();
    let c = chain(&path).await;
    let mut last_hash = String::new();
    for i in 0..4 {
        let out = c.append(leaf(&format!("digest-{i}"), AdmissionVerdict::Admitted)).await.unwrap();
        last_hash = out.leaf_hash.clone();
    }
    assert_eq!(c.len().await, 4);
    assert!(c.replay().await.is_ok());
    // merkle root + proof for the last leaf
    let root = c.root().await;
    assert_ne!(root, [0u8; 32]);
    let proof = c.prove(&last_hash).await.expect("proof exists");
    assert!(c.verify_proof(&last_hash, &proof).await);
    // proof for a fabricated hash fails
    let bad = "00".repeat(32);
    assert!(c.prove(&bad).await.is_none());

    // reopen from disk: chain + signatures verified again
    let c2 = chain(&path).await;
    assert_eq!(c2.len().await, 4);
    assert!(c2.replay().await.is_ok());
    assert!(c2.has_admission("digest-2").await);
    assert!(!c2.has_admission("digest-9").await);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn tampered_record_is_refused_on_open() {
    let path = tmp_path();
    let c = chain(&path).await;
    c.append(leaf("d1", AdmissionVerdict::Admitted)).await.unwrap();
    c.append(leaf("d2", AdmissionVerdict::Admitted)).await.unwrap();
    drop(c);
    // tamper: flip the verdict of the second leaf on disk
    let raw = std::fs::read_to_string(&path).unwrap();
    let mut lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
    let mut rec: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    // remove the record's signature (cannot be re-verified)
    rec["signature"] = serde_json::json!("00");
    lines[1] = serde_json::to_string(&rec).unwrap();
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    // same key as the writer: only the tampered signature can fail it now
    let sk2 = signing::SigningKey::from_bytes(&[42u8; 32]);
    let cfg2 = AuditChainConfig {
        path: path.clone(),
        signing_key: sk2.clone(),
        verifying_key: sk2.verifying_key(),
    };
    let reopened = AuditChain::open(cfg2).await;
    assert!(reopened.is_err(), "a record whose signature no longer matches must be refused on open");
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn broken_link_detected_by_replay() {
    // build a valid chain, then splice a foreign leaf in the middle
    let path = tmp_path();
    let c = chain(&path).await;
    c.append(leaf("d1", AdmissionVerdict::Admitted)).await.unwrap();
    let l2 = c.append(leaf("d2", AdmissionVerdict::Admitted)).await.unwrap();
    // manually append a leaf that claims the wrong previous hash
    let mut forged = leaf("d3", AdmissionVerdict::Admitted);
    forged.previous_leaf_hash = "genesis".into(); // wrong link
    // hash/sign/persist happen inside append(); simulate the tamper after:
    drop(c);
    // reopen and use its own append to add a legit leaf, then corrupt the link on disk
    let c2 = chain(&path).await;
    c2.append(leaf("d3", AdmissionVerdict::Admitted)).await.unwrap();
    drop(c2);
    // now tamper the middle leaf's previous_leaf_hash on disk to break the link
    let raw = std::fs::read_to_string(&path).unwrap();
    let mut lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
    let mut rec: AuditRecord = serde_json::from_str(&lines[1]).unwrap();
    // keep the leaf fields but point it at a wrong predecessor; signature is over
    // the leaf hash only, so the link integrity itself is what replay checks
    rec.leaf.previous_leaf_hash = "genesis".into();
    lines[1] = serde_json::to_string_pretty(&rec).unwrap().replace('\n', "");
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    let c3 = chain(&path).await;
    let replayed = c3.replay().await;
    assert!(replayed.is_err(), "chain link tampering must be detected");
    let _ = l2;
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn cold_start_replay_rebuilds_admitted_only() {
    let path = tmp_path();
    let c = chain(&path).await;
    c.append(leaf("d1", AdmissionVerdict::Admitted)).await.unwrap();
    c.append(leaf("d2", AdmissionVerdict::Rejected)).await.unwrap();
    c.append(leaf("d3", AdmissionVerdict::Admitted)).await.unwrap();
    let rebuilt = std::cell::RefCell::new(Vec::<String>::new());
    let n = nlcl_core::audit_chain::verify::cold_start_replay(&c, |leaf| {
        rebuilt.borrow_mut().push(leaf.candidate_digest.clone());
        Ok(())
    }).await.unwrap();
    assert_eq!(n, 2);
    assert_eq!(rebuilt.into_inner(), vec!["d1".to_string(), "d3".to_string()]);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn merkle_tree_proof_independent() {
    let leaves: Vec<[u8; 32]> = (0..5u8).map(|i| [i; 32]).collect();
    let tree = MerkleTree::build(leaves.clone());
    for (i, l) in leaves.iter().enumerate() {
        let p = tree.proof(i).unwrap();
        assert!(verify_proof(*l, &p), "proof for leaf {i} must verify");
    }
    // a wrong leaf fails its proof
    let p0 = tree.proof(0).unwrap();
    assert!(!verify_proof([9u8; 32], &p0));
}
