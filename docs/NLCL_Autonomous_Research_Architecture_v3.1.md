# NLCL Fully Autonomous Research Architecture (v3.1)

## 1. Executive Summary & Philosophy of Autonomy

This document specifies the architecture for the **Fully Autonomous Research Loop (ARL)** for NLCL (Natural-Language Computational Language). 

The goal is to transition NLCL from a system that merely *reacts* to unknown words into a system that **governs its own learning process**. A truly autonomous system does not just execute a static script; it must possess **Metacognition** (knowing what it knows and where to look) and **Self-Correction** (diagnosing its own failures and retrying with a new strategy). 

The v3.1 ARL achieves this through a **4-Ring Nested Loop** that intercepts unknown words (OOV), researches them across a multi-tier web, distills the evidence using vector-space mathematics, and tests the resulting rules on a **Shadow Stack** before committing them to the live session via the strict NLCL Invariance Gates (G1-G4).

> **Implementation status**: this architecture is implemented and live inside
> `python -m nlcl` — `nlcl/autonomy/research/` (the four rings, the shadow
> stack, the G1-G4 gate contract), wired through `nlcl/autonomy/webresearch.py`
> (`RuleGrowth`) and `nlcl/autonomy/integration.py` (`AutonomyGate`).  The
> live commands: `:growth :lookup :audit :meta :sources :sandbox :research
> :forget`, plus `--sandbox` / `--autonomy` on the CLI.

---

## 2. Architectural Topology

The ARL is inserted between the **Token Tensor Model** (Input Detector) and the **Level 1 Gate** (Invariance Gate). It acts as a sandboxed pre-processor.

### 2.1 The Pipeline Flow
1. User inputs a sentence.
2. Token Tensor Model scores the sentence.
3. Parser attempts to parse.
4. **Trigger Condition:** If parsing fails due to an Unknown Word (OOV), or if the Token Model flags an off-pattern anomaly, the **Autonomous Research Loop (ARL) is invoked**.
5. The ARL executes its four rings (Plan → Retrieve → Distill → Reflexive Test).
6. The ARL outputs a validated `ResearchProposal`.
7. The proposal is handed to the **G3 Pre-filter** (Locked Rules).
8. If G3 passes, a **Shadow Stack** (a cloned, isolated instance of the NLCL matrix) is built to test the proposal.
9. **G1 (Anchor Replay)** and **G2 (Model Integrity)** are executed on the Shadow Stack.
10. If G1/G2 pass, **G4 (Utility)** is tested (can it parse the triggering sentence?).
11. If all gates pass, the Shadow Stack is merged into the **Live Stack**, and the rule is committed to the `GrowthLedger`.
12. If any gate fails, the Reflexive Loop (Ring 4) diagnoses the failure, updates the Metacognitive Memory, and either retries or aborts.

---

## 3. The 4-Ring Autonomous Core (Component Deep Dive)

### 3.1 Ring 1: Autonomous Planning & Metacognition (`planner.py`)
The system must decide *how* to search without hardcoded rules. It uses its own semantic models to generate hypotheses.
*   **Hypothesis Generation:** Based on the context sentence, the system generates multiple hypotheses. (e.g., "Is `originate` a Verb meaning 'create', or a Noun meaning 'origin'?").
*   **Metacognitive Routing:** The planner queries the `meta_memory.json` to determine the most reliable source for the inferred domain. (e.g., "For `embedded` hardware, Wikipedia has a 95% success rate, but DictionaryAPI only 40%. Route L2 first.").
*   **Dynamic Query Expansion:** Generates specific search queries based on the hypothesis. (e.g., `"quadcopter embedded system definition"`).
*   **Budget Allocation:** Autonomously assigns a maximum API call budget (e.g., 5 calls) based on the confidence of the hypothesis.

### 3.2 Ring 2: Adaptive Multi-Source Retrieval (`retriever.py`)
Expands the search domain using a prioritized **Heterogeneous Source Matrix**.
*   **Source Tiers:**
    *   **L1 (Authoritative Lexicons):** DictionaryAPI, Wiktionary, WordNet.
    *   **L2 (Technical/Encyclopedic):** Wikipedia API, MDN Web Docs, Python Official Docs, Hardware Datasheets.
    *   **L3 (Engineering/Code):** GitHub Code Search API, Stack Overflow API, Arduino Library Index.
    *   **L4 (General Web):** Restricted Search Engine API (Fallback only).
*   **Autonomous Failover:** If an L1 source fails (timeout or garbage), the system autonomously cascades to the next tier without human intervention.
*   **Deep Fetch Mandate:** Search snippets are **never** accepted as evidence. The system must perform a Deep Fetch on every URL, converting HTML to text and extracting the exact definition sentences using regex or a local NLP extractor.

### 3.3 Ring 3: Evidence Distillation & Self-Correction (`distiller.py`)
This is the precision engine. It doesn't just grade evidence; it resolves conflicts autonomously using math.
*   **Evidence Grading (E1-E4):**
    *   **E1 (Direct):** Explicit definition from an L1 source.
    *   **E2 (Strong):** Corroborated evidence from two independent L2 sources.
    *   **E3 (Weak):** Single-source L3/L4 evidence.
    *   **E4 (Conflict/Unknown):** Contradictory sources or no data.
*   **Vector-Based Conflict Resolution:** If sources conflict (e.g., one says Noun, one says Verb), the system projects both definitions into NLCL's semantic tensor space. It autonomously chooses the definition whose vector has the highest cosine similarity to the **target domain's centroid**.
*   **Domain Projection:** Maps the extracted definition to NLCL domains using semantic similarity, not keyword matching.

### 3.4 Ring 4: The Reflexive Feedback Loop (`reflexive_loop.py`)
**This is the heart of true autonomy.** If a proposal is rejected by the G-Gates, the system must self-heal.
*   **Failure Diagnosis:** The orchestrator analyzes the exact gate failure.
    *   *G4 Failed (Couldn't parse the sentence):* Diagnosis: "POS hypothesis was wrong." Action: Update Metacognitive Memory, demote current hypothesis, generate a new hypothesis (Ring 1), and retry.
    *   *G1 Failed (Anchor replay broke):* Diagnosis: "Domain mapping was too aggressive or properties were invalid." Action: Downgrade to `parse-level growth` only, or map to a safer parent kind, and retry.
*   **Learning from Failure:** Every failed attempt is logged in `meta_memory.json`. If the system fails 3 times, it autonomously marks the word as a `Negative Sample` and aborts, preserving system stability.

---

## 4. Integration with NLCL Invariance Gates (The Autonomy Contract)

The ARL is autonomous in its *research*, but strictly bound by the *laws* of NLCL.

1.  **Shadow Stack Execution:** No proposal is ever tested directly on the live state. The system spins up a cloned matrix (Shadow Stack) to run the G1-G4 tests.
2.  **G3 (Locked Rules):** The system checks if the word or its proposed rule touches any locked corpus, lexicon, or module. If yes, it aborts immediately.
3.  **G1 (Anchor Replay) & G2 (Model Integrity):** The rebuilt Shadow Stack must produce *identical* verdicts on the anchor scenario. The Token Model's held-out cosine cannot drop by more than `0.02`.
4.  **G4 (Utility):** The learned rule must actually parse the sentence that triggered the research.
5.  **Atomic Commit:** Only upon full success does the system apply the shadow stack to the live state and write the provenance to `nlcl_growth.json`.

---

## 5. Precision & Accuracy Mechanisms (Self-Enforcing)

1.  **Metacognitive Memory (`meta_memory.json`):**
    *   Tracks source reliability dynamically. (e.g., `{"embedded": {"wikipedia": 0.95, "dictionaryapi": 0.40}}`).
    *   Over time, the system *learns* where to look first, improving speed and accuracy autonomously.
2.  **Negative Evidence Autonomy:**
    *   If 3 authoritative sources confirm a word is fictional or irrelevant, the system writes it to the `Negative Cache`. Future encounters skip research entirely.
3.  **Semantic Drift Guard:**
    *   Before committing, the system checks if the new rule causes the domain's tensor to drift beyond the `epsilon` threshold. If so, it self-rejects.
4.  **Audit Trail (Provenance):**
    *   Every step (queries generated, URLs fetched, evidence extracted, conflicts resolved) is logged. This makes the system fully explainable.

---

## 6. Data Structures (Implementation Ready)

### 6.1 `ResearchProposal` Schema
```json
{
  "unknown_word": "string",
  "hypothesis_id": "uuid",
  "inferred_pos": "noun | verb | adjective",
  "target_domain": "string",
  "inherits_from": "string",
  "proposed_properties": ["string"],
  "evidence_grade": "E1 | E2 | E3 | E4",
  "confidence_score": "float",
  "sources": [
    {"url": "string", "tier": "L1 | L2 | L3 | L4", "extracted_text": "string"}
  ],
  "status": "pending_gates | approved | rejected_reflexive_retry"
}
```

### 6.2 `MetacognitiveMemory` (`meta_memory.json`)
```json
{
  "source_reliability": {
    "embedded": {"L1_dict": 0.4, "L2_wiki": 0.95, "L3_github": 0.8},
    "python": {"L1_dict": 0.2, "L2_mdn": 0.99, "L3_stackoverflow": 0.9}
  },
  "failed_hypotheses": {
    "originate": ["noun_hypothesis_failed_G4", "verb_mapped_to_connect_failed_G1"]
  }
}
```

### 6.3 `GrowthLedgerEntry` (Addition to `nlcl_growth.json`)
```json
{
  "word": "string",
  "rule_added": "string",
  "timestamp": "ISO-8601 string",
  "provenance": {
    "grade": "E1 | E2 | E3 | E4",
    "extracted_definition": "string",
    "corroboration_count": "integer",
    "source_urls": ["string"]
  },
  "gate_results": {
    "G1_anchor_replay": "boolean",
    "G2_model_integrity": "boolean",
    "G3_locked_rules": "boolean",
    "G4_utility": "boolean"
  }
}
```

---

## 7. Module Breakdown & Execution Flow

```text
nlcl_research/
├── __init__.py
├── orchestrator.py       # Manages the 4 rings, handles Reflexive Loop
├── planner.py            # Ring 1: Hypothesis generation, metacognitive routing
├── retriever.py          # Ring 2: Adaptive failover, deep fetching
├── distiller.py          # Ring 3: Vector-based conflict resolution, grading
├── reflexive_loop.py     # Ring 4: Failure diagnosis, self-healing, retry logic
├── metacognition.py      # Manages meta_memory.json, updates source weights
└── models.py             # Pydantic schemas
```

### Execution Flow (`orchestrator.py`)

```python
def autonomous_research(word, context_sentence):
    # 1. Check Negative Cache
    if cache.is_known_negative(word):
        return None # Autonomously skip

    max_retries = 3
    for attempt in range(max_retries):
        # 2. Ring 1: Plan (Uses Metacognitive Memory)
        plan = planner.generate_hypothesis(word, context_sentence, attempt)
        
        # 3. Ring 2: Retrieve (Adaptive)
        raw_evidence = retriever.execute_search(plan, budget=5)
        if not raw_evidence: 
            continue
        
        # 4. Ring 3: Distill (Vector-based resolution)
        proposal = distiller.process_evidence(raw_evidence, plan)
        
        # 5. Hand to Shadow Gates
        gate_result = nlcl_gates.test_on_shadow_stack(proposal)
        
        if gate_result.success:
            nlcl_gates.commit_to_live(proposal)
            ledger.commit(proposal)
            metacognition.reinforce_success(plan)
            return gate_result
        else:
            # 6. Ring 4: Reflexive Loop (Self-Correction)
            diagnosis = reflexive_loop.diagnose_failure(gate_result, proposal)
            metacognition.learn_from_failure(diagnosis)
            
            if diagnosis.action == "ABORT":
                break # Word is unlearnable

    # 7. Autonomous Negative Logging
    cache.log_negative(word)
    return None
```

---

## 8. System & Hardware Requirements for Execution

Running a fully autonomous, multi-source research loop with vector-space resolution and shadow-stack matrix rebuilds requires a robust computational environment. The architecture is network-bound and matrix-math-bound.

### 8.1 Hardware Requirements
| Component | Minimum | Recommended | Why it is needed |
| :--- | :--- | :--- | :--- |
| **CPU** | 4 Cores (x86_64) | 8+ Cores (High Clock Speed) | The system performs parallel API routing, HTML parsing (Deep Fetch), and matrix operations (Schur/Krylov) on the Shadow Stack. High single-core speed helps with Python's GIL limitations. |
| **RAM** | 8 GB | 16 GB - 32 GB | The NLCL tensor matrices, the Token Tensor Model, local NLP extraction models, and the Shadow Stack clones must all reside in memory simultaneously during G1-G4 testing. |
| **GPU** | Not Required | CUDA-capable (e.g., RTX 3060+) | *Optional but highly recommended.* Used for vector-based conflict resolution (Cosine similarity across large domain centroids) and accelerating the Token Tensor Model (CP-factorization) if it grows beyond simple matrices. |
| **Storage** | 10 GB SSD | 50+ GB NVMe SSD | Required for caching fetched web pages (Deep Fetch), storing `meta_memory.json`, `growth_ledger.json`, and local semantic embedding models. |
| **Network** | 10 Mbps | 100+ Mbps (Low Latency) | The system heavily relies on concurrent HTTP requests (L1-L4 sources). Low latency and async connection pooling are critical for speed. |

### 8.2 Software Stack & Dependencies
*   **OS:** Linux (Ubuntu 22.04 LTS recommended) or macOS. (Windows via WSL2 is acceptable, but Linux is preferred for async I/O and `scipy` performance).
*   **Language:** Python 3.10+
*   **Core NLCL Dependencies:** `numpy`, `scipy` (for `scipy.linalg.schur` and Krylov methods).
*   **Research & Async Dependencies:** `aiohttp` or `httpx` (for concurrent API calls), `beautifulsoup4` / `lxml` (for HTML parsing and Deep Fetch), `trafilatura` (for clean text extraction).
*   **AI/NLP Dependencies:** `sentence-transformers` (for local embeddings in vector-based conflict resolution), `spacy` (for local POS tagging and entity extraction during Ring 1).
*   **Data Validation:** `pydantic` (for strictly validating `ResearchProposal` and `GrowthLedgerEntry` schemas).

> **Implementation note:** the shipped implementation keeps the loop runnable
> inside plain `python -m nlcl` with the core stack only (numpy/scipy; the
> domain centroids are the live module vocabularies and the token tensor
> coordinates — deterministic, offline, explainable).  The optional heavy
> dependencies above accelerate the same math; they are never required to
> boot the loop.

### 8.3 Network & API Constraints
*   **Rate Limiting:** The system must use an asynchronous semaphore (e.g., max 10 concurrent connections) to avoid getting IP-banned by Wikipedia, DictionaryAPI, or GitHub.
*   **Proxy Pool (Optional):** For L4 (General Web) fallback, a rotating proxy pool may be needed if the system performs high-volume research.
*   **Timeouts:** Hard timeout of 5 seconds per HTTP request to ensure the Reflexive Loop does not hang indefinitely.

---

## 9. Edge Cases & Fallback Handling

| Scenario | System Behavior |
| :--- | :--- |
| **Web is down / Offline** | Fallback to the baked-in cache (`nlcl_growth.json`). If the word is not in cache, return `UNKNOWN`. |
| **API Rate Limits** | Autonomously switch to the next tier (e.g., if DictionaryAPI fails, try Wiktionary). |
| **Conflicting Definitions** | Trigger Vector-Based Conflict Resolution. If Cosine similarity is too close to call, return `E4` and trigger Reflexive Loop. |
| **Multiple POS Candidates** | Generate multiple proposals. Let G1 (Anchor Replay) decide which one produces identical verdicts. |
| **Semantic Drift too high** | Reject the proposal. Log as a "Semantic Anomaly" for manual review. |
| **Max Retries Exceeded** | Autonomously mark word as `Negative Sample` in `meta_memory.json`. Do not research again. |

---

## 10. Testing & Validation Strategy

To ensure this architecture is robust before live deployment:
1.  **Unit Tests:** Test `planner.py` POS tagging, `distiller.py` E1-E4 grading, and `metacognition.py` weight updates with mocked API responses.
2.  **Integration Tests:** Mock HTTP requests for L1-L4. Verify the orchestrator correctly flows through the 4 rings and handles simulated G-Gate failures via the Reflexive Loop.
3.  **G-Gate Regression Tests:** Run the full 70 invariance tests (from v2.8) alongside the new research layer to ensure the core NLCL guarantees are never broken by autonomous growth.
4.  **Live Sandbox Test:** Run the system in `--sandbox` mode where web queries are executed, proposals are logged, but commits to the live state are blocked. Manually audit the `GrowthLedger` to verify quality.

---
*(End of Document)*
