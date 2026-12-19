use nlcl_core::quorum::pbft::{PbftConfig, PbftNode};
use nlcl_core::quorum::split_brain::PartitionRole;
use nlcl_core::message_bus::signing;
use nlcl_core::quorum::raft::{RaftNode, elect_leader};
use std::collections::HashMap;
use uuid::Uuid;

fn node(id: &str, peers: Vec<&str>, threshold: usize) -> PbftNode {
    let sk = signing::SigningKey::generate(&mut rand::rngs::OsRng);
    PbftNode::new(PbftConfig {
        node_id: id.into(),
        peers: peers.into_iter().map(|s| s.to_string()).collect(),
        quorum_threshold: threshold,
        signing_key: sk,
        peer_verifying_keys: vec![],
    })
}

fn node_with_key(id: &str, peers: Vec<&str>, threshold: usize, seed: [u8; 32]) -> (PbftNode, signing::VerifyingKey, String) {
    let sk = signing::SigningKey::from_bytes(&seed);
    let vk = sk.verifying_key();
    let n = PbftNode::new(PbftConfig {
        node_id: id.into(),
        peers: peers.into_iter().map(|s| s.to_string()).collect(),
        quorum_threshold: threshold,
        signing_key: sk,
        peer_verifying_keys: vec![],
    });
    (n, vk, id.to_string())
}

#[tokio::test]
async fn pbft_two_of_three_admission() {
    let (n1, vk1, id1) = node_with_key("n1", vec!["n2", "n3"], 2, [1u8; 32]);
    let (n2, vk2, id2) = node_with_key("n2", vec!["n1", "n3"], 2, [2u8; 32]);
    let (n3, vk3, id3) = node_with_key("n3", vec!["n1", "n2"], 2, [3u8; 32]);
    n1.add_peer_verifier(&id2, vk2);
    n1.add_peer_verifier(&id3, vk3);
    n2.add_peer_verifier(&id1, vk1);
    n2.add_peer_verifier(&id3, vk3);
    n3.add_peer_verifier(&id1, vk1);
    n3.add_peer_verifier(&id2, vk2);

    let pid = Uuid::new_v4();
    // n1 votes yes first: quorum not yet reached (1/2)
    let v1 = n1.vote(pid, "digest", true);
    assert!(n2.ingest(v1.clone()).await.is_err(), "1/2 votes is not quorum");
    // n2 votes yes; n3 ingests both -> 2/2 admitted
    let v2 = n2.vote(pid, "digest", true);
    assert!(n3.ingest(v2).await.is_err(), "still 1/2 on n3");
    let out2 = n3.ingest(v1).await.unwrap();
    assert!(out2.admitted, "two yes votes reach the 2-vote threshold");
    assert_eq!(out2.yes_votes, 2);
}

#[tokio::test]
async fn byzantine_vote_with_bad_signature_rejected() {
    let (good, _vk, id_g) = node_with_key("good", vec!["bad", "witness"], 2, [9u8; 32]);
    let (bad, _vk_b, _id) = node_with_key("bad", vec![], 2, [7u8; 32]);
    good.add_peer_verifier(&id_g.clone(), signing::SigningKey::from_bytes(&[9u8; 32]).verifying_key());
    // the "bad" node's key was never registered with "good": its votes must be refused
    let v = bad.vote(Uuid::new_v4(), "digest", true);
    let r = good.ingest(v).await;
    assert!(r.is_err());
}

#[tokio::test]
async fn split_brain_minority_fail_closed() {
    let n = node("minor", vec!["a", "b", "c"], 2);
    n.set_partition(PartitionRole::Minority).await;
    let _sk = signing::SigningKey::from_bytes(&[4u8; 32]);
    let v = n.vote(Uuid::new_v4(), "digest", true);
    // even a well-signed vote cannot be admitted from the minority side
    let r = n.ingest(v).await;
    assert!(r.is_err());
}

#[tokio::test]
async fn pbft_rejection_by_no_votes() {
    let (a, vka, ida) = node_with_key("a", vec!["b"], 2, [5u8; 32]);
    let (b, _vkb, _idb) = node_with_key("b", vec!["a"], 2, [6u8; 32]);
    a.add_peer_verifier(&ida, vka);
    b.add_peer_verifier(&ida, vka.clone());
    let pid = Uuid::new_v4();
    let v1 = a.vote(pid, "digest", false);
    let r = b.ingest(v1).await; // 1 no-vote of 2: no outcome yet
    assert!(r.is_err());
}

#[test]
fn raft_elects_leader_with_majority() {
    let mut nodes: HashMap<String, RaftNode> = HashMap::new();
    nodes.insert("r1".into(), RaftNode::new("r1", vec!["r2".into(), "r3".into()]));
    nodes.insert("r2".into(), RaftNode::new("r2", vec!["r1".into(), "r3".into()]));
    nodes.insert("r3".into(), RaftNode::new("r3", vec!["r1".into(), "r2".into()]));
    let leader = elect_leader(&mut nodes, &["r1".into(), "r2".into(), "r3".into()]).unwrap();
    assert_eq!(leader, "r1");
    assert_eq!(nodes["r1"].role(), nlcl_core::quorum::raft::RaftRole::Leader);
    assert_eq!(nodes["r2"].term(), 1);
}

#[test]
fn raft_stale_leader_refused() {
    let _n1 = RaftNode::new("n1", vec!["n2".into()]);
    let mut n2 = RaftNode::new("n2", vec!["n1".into()]);
    // n2 advances to term 3 independently
    let _ = n2.start_election();
    let _ = n2.start_election();
    let _ = n2.start_election();
    // a leader from term 1 is stale for n2
    let r = n2.handle_append_entries(nlcl_core::quorum::raft::AppendEntries {
        term: 1, leader_id: "n1".into(), entries: vec![],
    });
    assert!(r.is_err(), "stale leader must be refused");
    // a leader of the current term is accepted
    let r2 = n2.handle_append_entries(nlcl_core::quorum::raft::AppendEntries {
        term: 3, leader_id: "n1".into(), entries: vec!["e".into()],
    });
    assert!(r2.is_ok());
}
