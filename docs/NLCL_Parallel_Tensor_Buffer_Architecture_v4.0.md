# NLCL Parallel Tensor-Buffer Autonomous Architecture (v4.0)

## 1. Executive Summary

This document specifies the architecture for **NLCL v4.0**, a paradigm shift from sequential token processing to **Tensor Buffer-to-Buffer State Transitions** and **Parallelized Reasoning**. 

The previous versions (v3.x) treated the input as discrete tokens and the research loop as a sequential cascade. Version 4.0 fundamentally changes this:
1.  **Tensor Buffer Engine:** Input sentences are parsed into continuous **Tensor Buffers**. Syntactic and semantic tokens are encoded as multidimensional tensors. The system transitions from Buffer \(N\) to Buffer \(N+1\) via tensor operations (contractions and transformations), maintaining a continuous semantic state.
2.  **Parallel Reasoning Orchestrator (PRO):** When the system encounters an unknown concept or needs to generate a new domain module, it does not think linearly. It spawns **parallel tensor trajectories**—concurrently researching multiple hypotheses (e.g., Noun vs. Verb), querying multiple sources, and reasoning over retrieved code.
3.  **Domain Synthesis Engine:** By leveraging parallel search and tensor analysis, the system can autonomously design, validate, and commit entirely new Domain Modules (e.g., `robotics`) by extracting patterns from GitHub and web documentation.

> **Implementation status**: this architecture is implemented and live inside
> `python -m nlcl` — `nlcl/autonomy/v4/` (TBSM, PRO, DSE, HW), wired through
> `nlcl/autonomy/integration.py` (AutonomyGate).  Live commands: `:hw :profile
> :buffer :think :synthesize`, plus the `--profile` CLI flag and the
> `NLCL_PROFILE` / `NLCL_WORKERS` env overrides.

> **v4.1** extends this architecture with the Data Pipeline, the parallel
> multi-domain DSE and live thinking transparency — see
> `docs/NLCL_Data_Pipeline_Live_Thinking_v4.1.md` (`:data run`,
> `:thinklive`, `:thinkweb`, `:synthesize a b c`).

---

## 2. Core Architecture: The Parallel Tensor-Buffer Engine

### 2.1 The Tensor Buffer State Machine (TBSM)
Instead of a linear sequence, the input stream is divided into overlapping **Buffers** (chunks of 3-5 tokens). Each buffer is represented as a tensor.

*   **Tensor Definition:** Let a buffer at step \(t\) be denoted as \(\mathcal{B}_t \in \mathbb{R}^{D_s \times D_m \times E}\). 
    *   \(D_s\): Syntactic feature dimension (NLCL grammar rules).
    *   \(D_m\): Semantic feature dimension (content embeddings).
    *   \(E\): Entity dimension (mapping to the NLCL state matrix).
*   **Buffer-to-Buffer Transition:** The state transition from \(\mathcal{B}_{t-1}\) to \(\mathcal{B}_t\) is defined by a tensor contraction operator \(\mathcal{T}\):
    \[
 \mathcal{B}_t = \sigma( \mathcal{T} \times_1 \mathcal{B}_{t-1} + \mathcal{W} \times_2 \mathcal{X}_t ) 
\]
    Where \(\mathcal{X}_t\) is the new incoming token tensor, \(\mathcal{W}\) is the learned weight tensor, and \(\sigma\) is a non-linear activation (e.g., GELU or a custom NLCL projection).
*   **Buffer Analysis:** The Level-1 Gate and Token Model do not evaluate isolated tokens; they evaluate the **Buffer Tensor Trajectory**. The "Invariance Residual" is computed as the Frobenius norm of the tensor projecting outside the invariant subspace \(S\).

### 2.2 Parallel Reasoning Orchestrator (PRO)
When an anomaly (OOV or unknown domain) is detected, the PRO spawns parallel execution branches. "Thinking" in NLCL is defined as the simultaneous evaluation of multiple tensor trajectories.

*   **Concurrent Hypotheses:** If `originate` is unknown, the PRO spawns two parallel threads:
    *   *Thread A (Verb Hypothesis):* Maps to the `CREATE` action tensor.
    *   *Thread B (Noun Hypothesis):* Maps to the `ORIGIN` entity tensor.
*   **Concurrent Retrieval:** While hypotheses are being evaluated, the system simultaneously fires async API requests (L1 Dictionary, L2 Wikipedia, L3 GitHub) using `asyncio.gather()`.
*   **Parallel Code Synthesis:** If building a new domain (e.g., `robotics`), the system spawns parallel workers to scrape GitHub for robot control classes, parse the Python ASTs, and extract tensor-compatible operation signatures concurrently.

---

## 3. The 5-Ring Parallel Research Loop

The loop is upgraded to handle parallel tensor streams.

### 3.1 Ring 1: Parallel Tensor Hypothesis Generation (`planner.py`)
*   The Planner ingests the raw buffer tensor \(\mathcal{B}_t\).
*   It generates a **Tensor Hypothesis Tree**: A parallel set of possible syntactic/semantic mappings for the unknown buffer.
*   It allocates computational budgets to each branch based on the "attention weight" (confidence) of that branch.

### 3.2 Ring 2: Concurrent Multi-Source Retrieval (`retriever.py`)
*   **Async Tensor Queries:** The system translates tensor hypotheses into multiple web queries and fires them concurrently.
*   **Deep Fetch Streams:** As HTML streams arrive, they are immediately parsed and converted into "Evidence Tensors" (vector representations of definitions).
*   **No Blocking:** If L1 (Dictionary) is slow, L2 (Wikipedia) and L3 (GitHub) continue processing in parallel. The first high-confidence Evidence Tensor to return can trigger the next ring.

### 3.3 Ring 3: Tensor-Based Evidence Distillation (`distiller.py`)
*   **Vector Space Resolution:** Conflicting evidence is projected into the NLCL domain tensor space. The system calculates the cosine similarity between the Evidence Tensor and the target Domain Centroid Tensor.
*   The branch with the highest cosine similarity and lowest variance is selected.
*   **Domain Alignment:** If the word implies a new domain, the Distiller generates a **Domain Blueprint Tensor**.

### 3.4 Ring 4: Parallel Domain Synthesis & Code Generation (`synthesizer.py`)
*(New in v4.0 - Addresses the "Writing Domains" requirement)*
*   **AST Analysis:** The system takes the retrieved code (from GitHub/Wikipedia) and runs a parallel Abstract Syntax Tree (AST) parser.
*   **Rule Extraction:** It extracts methods, classes, and properties and maps them to NLCL tensor operations (e.g., `robot.move(distance)` becomes a new `MOVE` operation tensor for the `robotics` domain).
*   **Blueprint Construction:** It constructs a new `DomainModule` in memory, complete with tensor shapes for properties and behaviors.

### 3.5 Ring 5: Reflexive Parallel Feedback (`reflexive_loop.py`)
*   **Shadow Stack Simulation:** All parallel branches are tested simultaneously on isolated Shadow Stacks.
*   **Gate Evaluation:** G1-G4 gates evaluate the tensor trajectories.
*   **Autonomous Pruning:** Failed branches are pruned. Successful branches are merged.
*   **Metacognitive Update:** The system updates `meta_memory.json` with the parallel efficiency data (e.g., "GitHub code search was 80% successful for domain X, but DictionaryAPI failed").

---

## 4. Deep Dive: Tensor Buffer-to-Buffer Mechanics

To implement this in code, you must move away from lists of strings and use `numpy` or `torch` tensors.

```python
import torch

class TensorBufferEngine:
    def __init__(self, syntactic_dim, semantic_dim, entity_dim):
        # Weight tensor for buffer transition
        self.W = torch.randn(syntactic_dim, semantic_dim, entity_dim)
        self.T = torch.randn(entity_dim, entity_dim) # Transition operator

    def process_buffer(self, prev_buffer, new_tokens):
        # prev_buffer: shape (D_s, D_m, E)
        # new_tokens: shape (D_s, D_m, E)
        
        # 1. Tensor contraction (Buffer-to-Buffer)
        # Using einsum for multi-dimensional transition
        updated_buffer = torch.einsum('ijk,kl->ijl', prev_buffer, self.T) + new_tokens
        
        # 2. Non-linear activation (simulating semantic shift)
        return torch.relu(updated_buffer)
```

> **Implementation note:** the shipped engine is numpy-based with exactly this
> einsum contraction (`np.einsum("ijk,kl->ijl", B, T)`) plus a ReLU, so the
> loop boots with the core stack only; the operator is fitted on the locked
> corpus and spectrally clipped to a contraction (norm <= 1) so trajectories
> can never explode.

---

## 5. Deep Dive: Parallelized Search & Thinking

The "Thinking" process is distributed across multiple CPU cores or GPU threads.

### 5.1 Parallel Hypothesis Evaluation
```python
import asyncio

async def parallel_reasoning(unknown_word, context_tensor):
    # Spawn parallel hypotheses
    hypotheses = planner.generate_hypotheses(unknown_word, context_tensor)
    
    # Run retrieval and distillation concurrently for all hypotheses
    tasks = []
    for hyp in hypotheses:
        tasks.append(evaluate_hypothesis(hyp))
        
    # Gather results as they complete
    results = await asyncio.gather(*tasks)
    
    # Filter successful branches
    valid_proposals = [r for r in results if r.is_valid]
    return select_best_proposal(valid_proposals)

async def evaluate_hypothesis(hyp):
    # Concurrently hit L1, L2, L3
    evidence = await retriever.concurrent_fetch(hyp.queries)
    proposal = distiller.tensor_distill(evidence, hyp)
    # Test on Shadow Stack
    gate_result = await gates.test_async(proposal)
    return gate_result
```

### 5.2 Parallel Code Synthesis (Domain Generation)
When building a new domain, the system searches GitHub in parallel:
1.  *Worker A:* Scrapes repos for `class RobotController`.
2.  *Worker B:* Scrapes docs for `API endpoints`.
3.  *Worker C:* Parses StackOverflow for common patterns.
4.  *Aggregator:* Merges the ASTs into a single `DomainModule` tensor representation.

---

## 6. Integration with G1-G4 Shadow Stacks

The Invariance Gates must now handle parallel tensor streams.
*   **G3 (Locked Rules):** Checks the tensor representations against locked domain centroids.
*   **G1 (Anchor Replay):** Must run on the *entire parallel trajectory*. If any branch breaks the anchor scenario, that branch is pruned.
*   **G4 (Utility):** The synthesized domain module must successfully parse the original buffer tensor that triggered the research.

---

## 7. Data Structures (Implementation Ready)

### 7.1 `TensorResearchProposal`
```json
{
  "buffer_id": "uuid",
  "unknown_word": "string",
  "hypotheses": [
    {
      "type": "noun",
      "domain_target": "embedded",
      "confidence_tensor": [0.95, 0.02, 0.03],
      "evidence_vectors": [[0.1, 0.2, ...], [0.4, 0.5, ...]]
    }
  ],
  "status": "parallel_evaluating"
}
```

### 7.2 `DomainModuleBlueprint`
```json
{
  "domain_name": "robotics",
  "source_repos": ["github.com/ros/ros"],
  "tensor_operations": {
    "MOVE": {"syntactic_shape": [3, 4], "semantic_weight": [0.8, 0.1]},
    "READ_SENSOR": {"syntactic_shape": [2, 2], "semantic_weight": [0.3, 0.9]}
  },
  "gate_status": "pending_shadow_test"
}
```

---

## 8. Hardware & System Requirements (Optimized for Parallelism)

To run this architecture efficiently, the hardware must support high-throughput parallel tensor operations and concurrent network I/O.

| Component | Minimum | Recommended | Why it is needed |
| :--- | :--- | :--- | :--- |
| **CPU** | 8 Cores | 16+ Cores (e.g., AMD Ryzen 9 / Intel i9) | Parallel search (async I/O), AST parsing, and tensor math for multiple branches require significant CPU thread orchestration. |
| **GPU** | 8GB VRAM (e.g., RTX 3060) | 24GB+ VRAM (e.g., RTX 4090 / A6000) | **Crucial for v4.0.** Buffer-to-buffer tensor contractions, continuous semantic embeddings, and training the transition operators (\(\mathcal{T}\)) require high-throughput matrix multiplication. |
| **RAM** | 32 GB | 64 GB - 128 GB | Holding multiple Shadow Stacks (for parallel gate testing) and continuous tensor buffers in memory simultaneously. |
| **Network** | 100 Mbps | 1 Gbps (Low Latency) | The system fires hundreds of concurrent API requests. High bandwidth is needed to prevent bottlenecking the parallel retrieval ring. |

### 8.1 Software Stack
*   **Tensor Math:** `PyTorch` (preferred for GPU acceleration and auto-grad) or `JAX` (if you want functional tensor transformations).
*   **Parallelism:** `asyncio` (for I/O bound tasks), `concurrent.futures` or `torch.multiprocessing` (for CPU-bound AST parsing).
*   **Code Analysis:** `tree-sitter` (for highly parallel, incremental AST parsing of GitHub code).
*   **Vector Database:** `Milvus` or `Qdrant` (for storing and querying the semantic centroids of domains quickly).

> **Implementation note + the hardware-adaptive extension (user's idea):**
> the shipped stack keeps the loop runnable inside plain `python -m nlcl` with
> numpy/scipy/stdlib (`ast` for parsing; domain centroids as live module
> vocabularies) — the optional heavy stack above accelerates the same math.
> On top of that, the **hardware profiler** (`hardware.py`) detects the actual
> machine (CPU cores, RAM, GPU) and self-tunes the parallelism tier
> (low/mid/high/max): worker pools, deep-fetch pages, token rank, refit epochs,
> buffer window and network budget — so the SAME autonomous stack adapts
> itself to a weak laptop and to a GPU workstation with no config files
> (`NLCL_PROFILE=...` or `--profile` pins it; `:hw` shows the applied tuning).

### 8.3 Network & API Constraints
*   **Rate Limiting:** bounded concurrent connection pools per tier.
*   **Timeouts:** hard per-request timeout so the reflexive loop never hangs.

---

## 9. Code Structure

```text
nlcl_v4/
├── core/
│   ├── tensor_buffer_engine.py  # Buffer-to-buffer tensor transitions
│   ├── state_matrix.py          # NLCL Entity x Feature matrix
│   └── token_tensor_v4.py       # PyTorch-based token embedding
├── research/
│   ├── parallel_orchestrator.py # Spawns parallel thinking branches
│   ├── async_retriever.py       # Concurrent L1-L4 API fetching
│   ├── tensor_distiller.py      # Vector-based evidence resolution
│   └── domain_synthesizer.py    # Builds new domains from GitHub ASTs
├── gates/
│   ├── shadow_stack.py          # Clones state for parallel testing
│   ├── g1_anchor.py             # Validates tensor trajectories
│   └── g4_utility.py            # Tests new domains against triggers
└── models/
    └── schemas.py               # Pydantic/Tensor dataclasses
```

> **Implementation note:** in the shipped repo this maps to
> `nlcl/autonomy/v4/` (`tensor_buffer.py`, `parallel_orchestrator.py`,
> `domain_synthesizer.py`, `hardware.py`, `models.py`) on top of the existing
> v3.1 rings/gates — the gates are shared, not duplicated.

---
*(End of Document)*
