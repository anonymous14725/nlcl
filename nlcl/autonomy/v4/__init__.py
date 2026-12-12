"""nlcl.autonomy.v4 — the Parallel Tensor-Buffer Autonomous Architecture.

v4.0 was the paradigm shift on top of the v3.1 ARL: language is no longer a
sequence of tokens but a flow of TENSOR STATES, and thinking is PARALLEL:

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
                               sizes, refit epochs, network budget AND data
                               pipeline scale so the same autonomous stack
                               scales from a weak laptop to a GPU
                               workstation without config files — the
                               user's own requirement

v4.1 adds the research-focus layer on the SAME gates (never around them):

    R-D  (data_pipeline.py)   the Data Pipeline: the locked corpus becomes
                               a synthetic-data factory — transforms compose
                               candidate sentences, every candidate is
                               dry-run MEASURED through the interpreter (the
                               label is never invented), four quality gates
                               screen the set, and a K-fold-CV-selected
                               recipe refits the token model (the test split
                               is only ever touched by the final scoring)
    LIVE (live_think.py)      live thinking transparency: the ThinkEventBus
                               publishes every parallel step (spawn, evidence
                               land, prune, select, gate verdict); the
                               terminal shows it via :thinklive and any
                               browser on the machine watches it in real time
                               through :thinkweb (stdlib SSE, offline)
    DSE+ (domain_synthesizer.py)
                               multi-domain expansion: :synthesize a b c
                               synthesizes several domains CONCURRENTLY, each
                               through its own full gated ring (offline seed
                               domains: robotics, audio, blockchain,
                               bioinformatics)

Everything still commits through the same invariance gates (G1-G4) on a
shadow stack; v4 parallelizes the THINKING, never the SAFETY.
`python -m nlcl` boots it — there is no separate plugin.
"""
from .hardware import HardwareProfile, detect_hardware, profile_tuning
from .models import (BranchTrace, Buffer, BufferTrajectory, DomainBlueprint,
                     PipelineReport, SynthResult, SyntheticPair, ThinkingReport)
from .tensor_buffer import TensorBufferEngine, buffer_windows
from .parallel_orchestrator import ParallelReasoningOrchestrator
from .domain_synthesizer import DomainSynthesizer
from .data_pipeline import DataPipeline
from .live_think import (LiveThinkPrinter, ThinkEvent, ThinkEventBus,
                         ThinkWebViewer)

__version__ = "4.1"

__all__ = [
    "HardwareProfile", "detect_hardware", "profile_tuning",
    "TensorBufferEngine", "buffer_windows",
    "ParallelReasoningOrchestrator", "DomainSynthesizer", "DataPipeline",
    "Buffer", "BufferTrajectory", "BranchTrace", "ThinkingReport",
    "DomainBlueprint", "SynthResult", "PipelineReport", "SyntheticPair",
    "ThinkEvent", "ThinkEventBus", "LiveThinkPrinter", "ThinkWebViewer",
    "__version__",
]
