//! The Safety-Kernel decision mirror (Appendix A.6.4) — the Rust twin of
//! `nlcl/governance/safety_kernel_logic.py::kernel_decide`.
//!
//! PURE: no I/O, no globals, fully deterministic, `unsafe` forbidden at
//! the crate level.  The Python model checker cross-checks its decision
//! tables against an independent oracle; the Rust mirror is verified by
//! `crates/nlcl-core/tests/safety_kernel_tests.rs` (the same case table)
//! and can additionally be explored exhaustively with Kani:
//!
//! ```text
//! cargo kani -p nlcl-core --harness kernel_decide_harness
//! ```
//!
//! Decision rule (identical to the Python twin):
//!
//! ```text
//! ALLOW if and only if  kernel_up AND capability_ok AND policy_ok
//!                      AND limit_ok AND risk_ok
//! DENY  otherwise
//! HALT  when the kernel is unreachable (fail-closed, A.6.6)
//! ```

#![allow(dead_code)]

/// A principal resolved to a policy role: the OS kernel itself
/// (`Kernel`), the admin user, a plain (possibly named) user, or the
/// (possibly named) agent.  `None` for strangers — and there is NO way
/// to inherit the `Kernel` role by prefix games (`kernel:x` is not the
/// kernel).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Kernel,
    UserAdmin,
    User,
    Agent,
}

/// Resolve a principal to a role, mirroring `kernel_ipc.role_of`:
/// `user:admin` is exact-match only; named users (`user:bob`) are plain
/// users; named agents (`agent:worker`) are agents; anything else
/// resolves to nothing.
pub fn role_of(principal: &str) -> Option<Role> {
    match principal {
        "kernel" => Some(Role::Kernel),
        "user:admin" => Some(Role::UserAdmin),
        p if p == "user" || p.starts_with("user:") => Some(Role::User),
        p if p == "agent" || p.starts_with("agent:") => Some(Role::Agent),
        _ => None,
    }
}

/// The capability policy (CAPABILITY_MATRIX in the Python twin).
pub fn capability_ok(principal: &str, capability: &str) -> bool {
    match role_of(principal) {
        Some(Role::Kernel) => matches!(
            capability,
            "fs.read"
                | "fs.write"
                | "fs.sandbox"
                | "proc.spawn"
                | "net"
                | "usb"
                | "usb.confirmed"
                | "code.exec"
                | "pip"
                | "identity"
        ),
        Some(Role::UserAdmin) => matches!(
            capability,
            "fs.read"
                | "fs.write"
                | "fs.sandbox"
                | "proc.spawn"
                | "net"
                | "usb"
                | "usb.confirmed"
                | "code.exec"
                | "pip"
        ),
        Some(Role::User) => matches!(
            capability,
            "fs.read" | "fs.sandbox" | "net" | "code.exec"
        ),
        Some(Role::Agent) => matches!(
            capability,
            "fs.sandbox" | "code.exec" | "pip" | "usb"
        ),
        None => false,
    }
}

/// The risk policy (RISK_POLICY): C is identity-affecting and never
/// autonomous; B adds the agent; A is routine for every known role.
pub fn policy_ok(principal: &str, risk_class: &str) -> bool {
    match (risk_class, role_of(principal)) {
        ("A", Some(_)) => true,
        ("B", Some(Role::Kernel) | Some(Role::UserAdmin) | Some(Role::Agent)) => true,
        ("C", Some(Role::Kernel) | Some(Role::UserAdmin)) => true,
        _ => false,
    }
}

/// Resource limits (RESOURCE_LIMITS).  USB traffic requires explicit
/// confirmation; writes are capped at 64 MiB; spawn bursts at 32.
pub fn limit_ok(capability: &str, resource_bytes: u64, confirmed: bool,
                spawns_in_window: u32) -> bool {
    match capability {
        "fs.write" => resource_bytes <= 64 * 1024 * 1024,
        "usb" => confirmed,
        "proc.spawn" => spawns_in_window <= 32,
        _ => true,
    }
}

/// The decision: ALLOW / DENY / HALT (fail-closed, A.6.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny,
    Halt,
}

/// The single decision path — the mirror of the Python `kernel_decide`.
pub fn kernel_decide(kernel_up: bool, principal: &str, capability: &str,
                     risk_class: &str, resource_bytes: u64, confirmed: bool,
                     spawns_in_window: u32) -> Decision {
    if !kernel_up {
        return Decision::Halt; // fail-closed: down means HALT, never ALLOW
    }
    if !policy_ok(principal, risk_class) || !capability_ok(principal, capability) {
        return Decision::Deny;
    }
    if !limit_ok(capability, resource_bytes, confirmed, spawns_in_window) {
        return Decision::Deny;
    }
    Decision::Allow
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fail_closed_when_kernel_down() {
        for p in ["kernel", "user:admin", "agent", "stranger"] {
            assert_eq!(kernel_decide(false, p, "fs.read", "A", 0, true, 0),
                       Decision::Halt, "down kernel must HALT for {p}");
        }
    }

    #[test]
    fn agents_cannot_impersonate_the_kernel() {
        // 'kernel:x' inherits NOTHING (prefix game closed)
        assert_eq!(kernel_decide(true, "kernel:x", "identity", "C", 0, true, 0),
                   Decision::Deny);
        // 'user:admin:2' is a plain user at best
        assert!(!capability_ok("user:admin:2", "fs.write"));
        // named agents keep exactly the agent's caps
        assert!(capability_ok("agent:worker", "code.exec"));
        assert!(!capability_ok("agent:worker", "identity"));
    }

    #[test]
    fn risk_c_is_never_autonomous() {
        assert_eq!(kernel_decide(true, "agent", "identity", "C", 0, true, 0),
                   Decision::Deny);
        assert_eq!(kernel_decide(true, "kernel", "identity", "C", 0, true, 0),
                   Decision::Allow);
    }

    #[test]
    fn resource_limits_are_enforced() {
        assert_eq!(kernel_decide(true, "kernel", "fs.write", "A",
                                 64 * 1024 * 1024, true, 0),
                   Decision::Allow);
        assert_eq!(kernel_decide(true, "kernel", "fs.write", "A",
                                 64 * 1024 * 1024 + 1, true, 0),
                   Decision::Deny);
        assert_eq!(kernel_decide(true, "agent", "usb", "B", 0, false, 0),
                   Decision::Deny); // unconfirmed hardware write
        assert_eq!(kernel_decide(true, "agent", "usb", "B", 0, true, 0),
                   Decision::Allow);
    }
}
