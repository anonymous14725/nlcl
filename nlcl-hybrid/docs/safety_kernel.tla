---------------------------- MODULE safety_kernel ---------------------------
(* The Safety-Kernel specification of Appendix A.6 (NLCL AgentOS v3.1,
   architecture v9.0).  Model-checked offline by
   nlcl.governance.safety_kernel_logic.model_check(), which explores the
   decision domain exhaustively against an independent oracle; run TLC
   when a TLA+ toolchain exists:

       java -cp tla2tools.jar tlc2.TLC safety_kernel.tla

   This spec is self-contained: RiskAllows and LimitsAllow below are
   DEFINED here (they mirror RISK_POLICY / RESOURCE_LIMITS of the
   Python twin) — earlier revisions left RiskAllows undefined, which a
   TLC run would reject outright.
*)
EXTENDS Naturals, Sequences, TLC

CONSTANTS
    principals,      \* {kernel, user, user:admin, agent, unknown}
    capabilities,    \* {fs.read, fs.write, usb, net, identity, ...}
    riskClasses      \* {A, B, C}

VARIABLES
    kernelUp,        \* the kernel process is reachable
    lastDecision     \* ALLOW | DENY | HALT

TypeInvariant ==
    /\ kernelUp \in BOOLEAN
    /\ lastDecision \in {"ALLOW", "DENY", "HALT"}

\* risk policy transcribed from the Python twin (RISK_POLICY):
\*   A -> every principal; B -> kernel, user:admin, agent;
\*   C -> kernel, user:admin only (never autonomous)
RiskClassAllows(r, p) ==
    IF r = "A" THEN p \in {"kernel", "user", "user:admin", "agent"}
    ELSE IF r = "B" THEN p \in {"kernel", "user:admin", "agent"}
    ELSE IF r = "C" THEN p \in {"kernel", "user:admin"}
    ELSE FALSE

\* capability matrix transcribed from the Python twin
\* (CAPABILITY_MATRIX) — deliberately a subset here: TLC enumerates a
\* finite model, the Python oracle checks the full matrix.
Grants(p, c) ==
    \/ /\ p = "kernel"
       /\ c \in {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                 "net", "usb", "code.exec", "pip", "identity"}
    \/ /\ p = "user:admin"
       /\ c \in {"fs.read", "fs.write", "fs.sandbox", "proc.spawn",
                 "net", "usb", "code.exec", "pip"}
    \/ /\ p = "user"
       /\ c \in {"fs.read", "fs.sandbox", "net", "code.exec"}
    \/ /\ p = "agent"
       /\ c \in {"fs.sandbox", "code.exec", "pip", "usb"}

\* resource limits transcribed from the Python twin:
\*   fs.write <= 64 MiB; usb requires confirmation; proc.spawn <= 32
LimitsAllow(c, resource) ==
    IF c = "fs.write" THEN resource.bytes <= 64 * 1024 * 1024
    ELSE IF c = "usb" THEN resource.confirmed = TRUE
    ELSE IF c = "proc.spawn" THEN resource.spawnsInWindow <= 32
    ELSE TRUE

Decide(p, r, c, resource) ==
    IF ~kernelUp
    THEN << "HALT" >>                \* fail-closed: down means HALT
    ELSE IF /\ RiskClassAllows(r, p)
         /\ Grants(p, c)
         /\ LimitsAllow(c, resource)
    THEN << "ALLOW" >>
    ELSE << "DENY" >>

\* The two invariants the Python model_check verifies as well
\* (safety_kernel_logic.INVARIANTS).
NoUnsafeState ==
    \A p \in principals, r \in riskClasses, c \in capabilities :
        (Decide(p, r, c, [bytes |-> 100, confirmed |-> FALSE,
                           spawnsInWindow |-> 0])[1] = "ALLOW")
          => (kernelUp /\ Grants(p, c) /\ RiskClassAllows(r, p))

FailClosed ==
    \A p \in principals, r \in riskClasses, c \in capabilities :
        ~kernelUp => Decide(p, r, c,
                            [bytes |-> 100, confirmed |-> FALSE,
                             spawnsInWindow |-> 0])[1] = "HALT"

Init ==
    /\ kernelUp = TRUE
    /\ lastDecision = "DENY"

Next ==
    \/ \E p \in principals, r \in riskClasses, c \in capabilities :
         lastDecision' = Decide(p, r, c, [bytes |-> 100,
                                          confirmed |-> FALSE,
                                          spawnsInWindow |-> 0])[1]
    \/ kernelUp' = FALSE        \* the kernel can die; the agent cannot
                                \* bring it back

\* TLA+ invariant to check with TLC:
\*   Inv == /\ TypeInvariant /\ NoUnsafeState /\ FailClosed
Inv == /\ TypeInvariant /\ NoUnsafeState /\ FailClosed
=============================================================
