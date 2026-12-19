use blake3::Hasher;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleTree {
    pub leaves: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub siblings: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Hasher::new();
    hasher.update(a);
    hasher.update(b);
    *hasher.finalize().as_bytes()
}

impl MerkleTree {
    pub fn build(leaf_hashes: Vec<[u8; 32]>) -> Self {
        if leaf_hashes.is_empty() {
            return Self { leaves: vec![], root: [0u8; 32] };
        }
        let mut level = leaf_hashes.clone();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for chunk in level.chunks(2) {
                let a = &chunk[0];
                let b = if chunk.len() > 1 { &chunk[1] } else { &chunk[0] };
                next.push(hash_pair(a, b));
            }
            level = next;
        }
        Self { leaves: leaf_hashes, root: level[0] }
    }

    pub fn proof(&self, leaf_index: usize) -> Option<MerkleProof> {
        if leaf_index >= self.leaves.len() {
            return None;
        }
        let mut siblings = Vec::new();
        let mut index = leaf_index;
        let mut level = self.leaves.clone();
        while level.len() > 1 {
            let sibling = if index % 2 == 0 {
                if index + 1 < level.len() { level[index + 1] } else { level[index] }
            } else {
                level[index - 1]
            };
            siblings.push(sibling);
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for chunk in level.chunks(2) {
                let a = &chunk[0];
                let b = if chunk.len() > 1 { &chunk[1] } else { &chunk[0] };
                next.push(hash_pair(a, b));
            }
            level = next;
            index /= 2;
        }
        Some(MerkleProof { leaf_index, siblings, root: self.root })
    }
}

pub fn verify_proof(leaf: [u8; 32], proof: &MerkleProof) -> bool {
    let mut current = leaf;
    let mut index = proof.leaf_index;
    for sibling in &proof.siblings {
        let mut hasher = Hasher::new();
        if index % 2 == 0 {
            hasher.update(&current);
            hasher.update(sibling);
        } else {
            hasher.update(sibling);
            hasher.update(&current);
        }
        current = *hasher.finalize().as_bytes();
        index /= 2;
    }
    current == proof.root
}
