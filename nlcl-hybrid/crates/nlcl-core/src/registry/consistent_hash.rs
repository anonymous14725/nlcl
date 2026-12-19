use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub agent_id: Uuid,
    pub capability: String,
    pub tenant_id: String,
    pub health: bool,
    pub load: f64,
    pub signature: Vec<u8>,
}

pub struct ServiceRegistry {
    entries: DashMap<String, Vec<CapabilityEntry>>, // capability -> entries
    ring: DashMap<u64, (String, Uuid)>,              // hash -> (capability, agent_id)
    next_vnode: AtomicU64,
}

impl ServiceRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            entries: DashMap::new(),
            ring: DashMap::new(),
            next_vnode: AtomicU64::new(0),
        })
    }

    pub fn register(&self, entry: CapabilityEntry) {
        // Add entry
        self.entries.entry(entry.capability.clone()).or_default().push(entry.clone());
        // Add virtual nodes to consistent hash ring
        for _ in 0..16 {
            let vnode_id = self.next_vnode.fetch_add(1, Ordering::SeqCst);
            let key = blake3::hash(format!("{}:{}:{}", entry.capability, entry.agent_id, vnode_id).as_bytes());
            let hash = u64::from_le_bytes(key.as_bytes()[..8].try_into().unwrap());
            self.ring.insert(hash, (entry.capability.clone(), entry.agent_id));
        }
    }

    pub fn unregister(&self, agent_id: &Uuid) {
        self.entries.retain(|_, v| { v.retain(|e| &e.agent_id != agent_id); !v.is_empty() });
        self.ring.retain(|_, (_, aid)| aid != agent_id);
    }

    pub fn lookup(&self, capability: &str, tenant: &str) -> Result<CapabilityEntry> {
        // Filter by capability and tenant, prefer healthy and least loaded
        let candidates = self.entries.get(capability)
            .ok_or_else(|| NlclError::Registry(format!("unknown capability {capability}")))?;
        let mut best: Option<&CapabilityEntry> = None;
        for c in candidates.iter() {
            if c.tenant_id != tenant || !c.health { continue; }
            if best.map_or(true, |b| c.load < b.load) {
                best = Some(c);
            }
        }
        best.cloned().ok_or_else(|| NlclError::Registry(format!("no healthy {capability} for tenant {tenant}")))
    }

    pub fn lookup_ring(&self, key: &str) -> Option<(String, Uuid)> {
        if self.ring.is_empty() {
            return None;
        }
        let key_hash = u64::from_le_bytes(blake3::hash(key.as_bytes()).as_bytes()[..8].try_into().unwrap());
        // smallest ring hash >= key_hash, else wrap to smallest
        let mut hashes: Vec<u64> = self.ring.iter().map(|r| *r.key()).collect();
        hashes.sort_unstable();
        let target = hashes.iter().find(|h| **h >= key_hash).copied().unwrap_or(hashes[0]);
        self.ring.get(&target).map(|r| r.value().clone())
    }

    pub fn mark_unhealthy(&self, agent_id: &Uuid) {
        for mut entry in self.entries.iter_mut() {
            for e in entry.iter_mut() {
                if &e.agent_id == agent_id { e.health = false; }
            }
        }
    }

    pub fn capabilities(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.key().clone()).collect()
    }
}

impl Default for ServiceRegistry {
    fn default() -> Self {
        Self {
            entries: DashMap::new(),
            ring: DashMap::new(),
            next_vnode: AtomicU64::new(0),
        }
    }
}
