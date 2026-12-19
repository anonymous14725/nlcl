//! Minimal Raft leader-election core (the blueprint names the module; the full
//! Raft log replication is out of scope and documented as such).
//!
//! What is implemented here is the safety-relevant part of leader election:
//! terms are monotonic, a node only votes once per term for the highest
//! candidate it has seen, and a leader is established at a majority of votes.
//! Log replication itself is deliberately NOT implemented (the PBFT module
//! covers quorum admission; the interface below leaves `entries` as a hook).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use crate::error::{NlclError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RaftRole {
    Follower,
    Candidate,
    Leader,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestVote {
    pub term: u64,
    pub candidate_id: String,
    pub last_log_index: u64,
    pub last_log_term: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoteReply {
    pub term: u64,
    pub granted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppendEntries {
    pub term: u64,
    pub leader_id: String,
    pub entries: Vec<String>, // opaque log entries (hook; not replicated here)
}

pub struct RaftNode {
    pub id: String,
    pub peers: Vec<String>,
    role: RaftRole,
    current_term: u64,
    voted_for: Option<String>,
    votes_received: Vec<String>,
    last_log_index: u64,
    last_log_term: u64,
    leader: Option<String>,
}

impl RaftNode {
    pub fn new(id: impl Into<String>, peers: Vec<String>) -> Self {
        Self {
            id: id.into(),
            peers,
            role: RaftRole::Follower,
            current_term: 0,
            voted_for: None,
            votes_received: vec![],
            last_log_index: 0,
            last_log_term: 0,
            leader: None,
        }
    }

    pub fn role(&self) -> RaftRole {
        self.role
    }

    pub fn term(&self) -> u64 {
        self.current_term
    }

    pub fn leader(&self) -> Option<&str> {
        self.leader.as_deref()
    }

    /// Follower side of RequestVote: one vote per term, log up-to-date check.
    pub fn handle_request_vote(&mut self, rv: RequestVote) -> VoteReply {
        if rv.term < self.current_term {
            return VoteReply { term: self.current_term, granted: false };
        }
        if rv.term > self.current_term {
            // higher term seen: step down, clear vote
            self.current_term = rv.term;
            self.voted_for = None;
            self.role = RaftRole::Follower;
            self.leader = None;
        }
        let log_ok = rv.last_log_index >= self.last_log_index
            && rv.last_log_term >= self.last_log_term;
        let can_grant = self.voted_for.is_none() || self.voted_for.as_deref() == Some(&rv.candidate_id);
        let granted = log_ok && can_grant;
        if granted {
            self.voted_for = Some(rv.candidate_id.clone());
        }
        VoteReply { term: self.current_term, granted }
    }

    /// Candidate side: start an election at the next term.
    pub fn start_election(&mut self) -> RequestVote {
        self.current_term += 1;
        self.role = RaftRole::Candidate;
        self.voted_for = Some(self.id.clone());
        self.votes_received = vec![self.id.clone()];
        self.leader = None;
        RequestVote {
            term: self.current_term,
            candidate_id: self.id.clone(),
            last_log_index: self.last_log_index,
            last_log_term: self.last_log_term,
        }
    }

    /// Candidate side: tally a vote reply. Leader when a majority granted.
    pub fn tally_vote(&mut self, from: String, reply: VoteReply) -> Result<bool> {
        if reply.term > self.current_term {
            self.current_term = reply.term;
            self.role = RaftRole::Follower;
            self.voted_for = None;
            return Ok(false);
        }
        if self.role != RaftRole::Candidate {
            return Err(NlclError::Quorum("not a candidate".into()));
        }
        if reply.granted && !self.votes_received.contains(&from) {
            self.votes_received.push(from);
        }
        let majority = self.peers.len().div_ceil(2) + 1;
        if self.votes_received.len() >= majority {
            self.role = RaftRole::Leader;
            self.leader = Some(self.id.clone());
            return Ok(true);
        }
        Ok(false)
    }

    /// Follower side of AppendEntries: legitimate leader for the term.
    pub fn handle_append_entries(&mut self, ae: AppendEntries) -> Result<VoteReply> {
        if ae.term < self.current_term {
            return Err(NlclError::Quorum(format!("stale leader {} (term {} < {})", ae.leader_id, ae.term, self.current_term)));
        }
        self.current_term = ae.term;
        self.role = RaftRole::Follower;
        self.leader = Some(ae.leader_id);
        self.last_log_index += ae.entries.len() as u64;
        Ok(VoteReply { term: self.current_term, granted: true })
    }
}

/// Deterministic helper: which node wins an election given a fixed order.
pub fn elect_leader(nodes: &mut HashMap<String, RaftNode>, order: &[String]) -> Result<String> {
    let first = order.first().ok_or_else(|| NlclError::Quorum("empty order".into()))?.clone();
    let rv = nodes.get_mut(&first)
        .ok_or_else(|| NlclError::Quorum(format!("unknown node {first}")))?
        .start_election();
    for voter in order.iter().skip(1) {
        let reply = nodes.get_mut(voter)
            .ok_or_else(|| NlclError::Quorum(format!("unknown node {voter}")))?
            .handle_request_vote(rv.clone());
        let became_leader = nodes.get_mut(&first)
            .ok_or_else(|| NlclError::Quorum("candidate vanished".into()))?
            .tally_vote(voter.clone(), reply)?;
        if became_leader {
            return Ok(first);
        }
    }
    Err(NlclError::Quorum("no majority elected".into()))
}
