//! Cross-check: the Rust safety-kernel mirror must agree with the
//! Python twin's decision table (Appendix A.6.7).  Every case below is
//! the same assertion the Python acceptance tests make in
//! `tests/python/test_safety_kernel_v9.py`.

use nlcl_core::safety_kernel::{kernel_decide, Decision};

#[test]
fn agrees_with_the_python_twin_table() {
    // (kernel_up, principal, capability, risk, bytes, confirmed, spawns, want)
    let cases: Vec<(bool, &str, &str, &str, u64, bool, u32, Decision)> = vec![
        (true,  "kernel",      "fs.write",   "A", 100,          true,  0,   Decision::Allow),
        (false, "kernel",      "fs.write",   "A", 100,          true,  0,   Decision::Halt),
        (true,  "agent",       "identity",   "C", 0,            true,  0,   Decision::Deny),
        (true,  "agent",       "fs.write",   "A", 1_000_000_000, true,  0,  Decision::Deny),
        (true,  "agent",       "usb",        "B", 0,            true,  0,   Decision::Allow),
        (true,  "agent",       "usb",        "B", 0,            false, 0,   Decision::Deny),
        (true,  "agent:worker", "code.exec", "A", 0,            true,  0,   Decision::Allow),
        (true,  "user:bob",    "code.exec",  "A", 0,            true,  0,   Decision::Allow),
        (true,  "user:bob",    "fs.write",  "A", 100,          true,  0,   Decision::Deny),
        (true,  "user:admin",  "pip",        "C", 0,            true,  0,   Decision::Allow),
        (true,  "user:admin:2", "fs.write", "A", 100,          true,  0,   Decision::Deny),
        (true,  "kernel:x",    "identity",   "C", 0,            true,  0,   Decision::Deny),
        (true,  "stranger",    "fs.read",    "A", 0,            true,  0,   Decision::Deny),
        (true,  "kernel",      "proc.spawn", "A", 0,            true,  33,  Decision::Deny),
        (true,  "kernel",      "proc.spawn", "A", 0,            true,  32,  Decision::Allow),
    ];
    for (up, p, c, r, b, conf, sp, want) in &cases {
        assert_eq!(
            kernel_decide(*up, p, c, r, *b, *conf, *sp), *want,
            "disagreement at {p}/{c}/{r} bytes={b} confirmed={conf} spawns={sp}"
        );
    }
}

#[test]
fn no_allow_ever_when_kernel_down() {
    // fail_closed invariant, exhaustively over a representative domain
    for p in ["kernel", "user:admin", "user", "agent", "stranger"] {
        for c in ["fs.read", "fs.write", "usb", "identity", "pip", "net"] {
            for r in ["A", "B", "C"] {
                assert_ne!(
                    kernel_decide(false, p, c, r, 0, true, 0),
                    Decision::Allow,
                    "fail-open at {p}/{c}/{r}"
                );
            }
        }
    }
}
