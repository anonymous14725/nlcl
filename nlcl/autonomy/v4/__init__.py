"""nlcl.autonomy.v4 — the Parallel Tensor-Buffer Autonomous Architecture (v4.0).

A paradigm shift on top of the v3.1 ARL: language is no longer a sequence of
tokens but a flow of TENSOR STATES, and thinking is PARALLEL:

    TBSM (tensor_buffer.py)    input sentences are parsed into overlapping
                               Tensor Buffers; the state flows from Buffer
                               N to Buffer N+1 through a tensor contraction
                               (numpy einsum) with a learned transition
                               operator; the trajectory, not the isolated
                               token, is what the gates analyze
    PRO  (parallel_orchestrator.py)
                               the Parallel Reasoning Orchestrator: when a
                               buffer goes off-pattern, the system thinks in
                               PARALLEL BRANCHES — every POS hypothesis gets
                               its own branch, retrieval fires concurrently
                               across branches and tiers, the best branch's
                               proposal is handed to the shadow-stack gates
                               and the failed branches are pruned
    DSE  (domain_synthesizer.py)
                               the Domain Synthesis Engine: when the evidence
                               says the word belongs to a domain NLCL does
                               not have, parallel workers research the
                               domain's code on the web, parse the Python
                               ASTs, extract classes/methods/properties and
                               synthesize a brand-new DomainModule — gated by
                               a core regression before it is ever used
    HW   (hardware.py)         the hardware profiler: NLCL detects the
                               machine it is running on (CPU cores, RAM, GPU)
                               and AUTO-TUNES its own parallelism, buffer
                               sizes, refit epochs and network budget so the
                               same autonomous stack scales from a weak
                               laptop to a GPU workstation without config
                               files — the user's own requirement

Everything still commits through the same invariance gates (G1-G4) on a
shadow stack; v4.0 parallelizes the THINKING, never the SAFETY.
`python -m nlcl` boots it — there is no separate plugin.
"""
from .hardware import HardwareProfile, detect_hardware, profile_tuning
from .models import (BranchTrace, Buffer, BufferTrajectory, DomainBlueprint,
                     SynthResult, ThinkingReport)
from .tensor_buffer import TensorBufferEngine, buffer_windows
from .parallel_orchestrator import ParallelReasoningOrchestrator
from .domain_synthesizer import DomainSynthesizer

__version__ = "4.0"

__all__ = [
    "HardwareProfile", "detect_hardware", "profile_tuning",
    "TensorBufferEngine", "buffer_windows",
    "ParallelReasoningOrchestrator", "DomainSynthesizer",
    "Buffer", "BufferTrajectory", "BranchTrace", "ThinkingReport",
    "DomainBlueprint", "SynthResult", "__version__",
]
