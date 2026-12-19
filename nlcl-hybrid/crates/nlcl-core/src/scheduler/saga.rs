use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Semaphore;
use uuid::Uuid;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone)]
pub struct AgentExecutionGraph {
    pub workflow_id: Uuid,
    pub nodes: Vec<WorkflowNode>,
    pub edges: Vec<(usize, usize)>, // (from, to)
}

#[derive(Debug, Clone)]
pub struct WorkflowNode {
    pub node_id: Uuid,
    pub agent_role: String,
    pub cpu_cores: u32,
    pub memory_mb: u64,
    pub expected_duration_s: u64,
}

pub struct SagaScheduler {
    max_parallel: usize,
    semaphore: Arc<Semaphore>,
}

impl SagaScheduler {
    pub fn new(max_parallel: usize) -> Self {
        Self {
            max_parallel,
            semaphore: Arc::new(Semaphore::new(max_parallel)),
        }
    }

    pub fn max_parallel(&self) -> usize {
        self.max_parallel
    }

    /// Topological order: returns nodes in dependency order.
    /// Deterministic: a FIFO queue is used, so equal-indegree nodes come out in index order.
    pub fn topo_sort(graph: &AgentExecutionGraph) -> Result<Vec<usize>> {
        let n = graph.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for (a, b) in &graph.edges {
            indegree[*b] += 1;
            adj.entry(*a).or_default().push(*b);
        }
        // FIFO: nodes become ready in deterministic (index) order
        let mut queue: std::collections::VecDeque<usize> =
            (0..n).filter(|i| indegree[*i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(i) = queue.pop_front() {
            order.push(i);
            if let Some(children) = adj.get(&i) {
                for &c in children {
                    indegree[c] -= 1;
                    if indegree[c] == 0 { queue.push_back(c); }
                }
            }
        }
        if order.len() != n {
            return Err(NlclError::Scheduler("cycle detected in workflow graph".into()));
        }
        Ok(order)
    }

    pub async fn acquire(&self) -> Result<tokio::sync::OwnedSemaphorePermit> {
        self.semaphore.clone().acquire_owned().await
            .map_err(|e| NlclError::Scheduler(format!("acquire failed: {e}")))
    }

    pub fn try_acquire(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        self.semaphore.clone().try_acquire_owned().ok()
    }

    pub fn available(&self) -> usize {
        self.semaphore.available_permits()
    }
}
