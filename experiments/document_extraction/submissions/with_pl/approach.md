# Approach: BEAVER-style Structure-Aware Section Selection with PAVE Validation

## Training Data Observations
- 3000 unique tasks in training data (150 contracts x 20 clause types)
- ~47.5% of training tasks are "impossible" (clause not present)
- Answer word counts: min=1, median=26, max=333, mean=35.4
- Contracts range from ~645 bytes to ~300KB (mean ~51KB)
- Some clause types (Document Name, Parties, dates) almost always appear in preamble
- Other clause types (Non-Compete, Liquidated Damages, ROFR) are absent >60% of the time

## Paper Lantern Research

### Step 1: explore_approaches
Query: "Extractive clause identification from long legal contracts: 50 contracts (~12K tokens each), 20 clause types, SQuAD-style span extraction with token-level F1 scoring. ~52-70% of clause/contract pairs have no matching clause. Contracts are dense legal text with evidence scattered across sections. Best LLM baselines get F1 0.39-0.48. Using black-box LLM API (Gemini Flash). Have 150 training contracts with gold spans."

PL returned 5 approach families:
1. **BEAVER: Training-Free Prompt Compression (Page-Level Selection)** - RESEARCH_NOVEL, GOOD_FIT, HIGH impact
2. Domain-Aware Query Operators (Halo) - RESEARCH_INFORMED, PARTIAL_FIT
3. Hierarchical Retrieval & Chunking (PAKTON/BookRAG) - RESEARCH_INFORMED, GOOD_FIT
4. Self-Reflection / Abstention Loop (Legal-DC) - RESEARCH_INFORMED, GOOD_FIT
5. In-Document Few-Shot Recycling (DOUBLEDIPPER) - RESEARCH_NOVEL, PARTIAL_FIT

### Step 2: deep_dive on BEAVER
Technique: "BEAVER: Training-Free Hierarchical Prompt Compression via Structure-Aware Page Selection for long legal contract clause extraction."

Feasibility verdict: **PROTOTYPE**

Key implementation recipe from PL:
- Parse contracts into logical sections
- Compute hybrid scores: lambda * cosine_similarity + (1-lambda) * lexical_ITF
- Select top-k sections within token budget
- Add sentence-level smoothing to avoid cutting clauses
- lambda=0.7 default, but legal domain may benefit from more lexical (lambda=0.6)

## Primary Technique Implemented: BEAVER Hybrid Retrieval + PAVE Validation

### What I implemented:
1. **Structure-aware section splitting**: Parse contracts into sections using heading/numbering patterns (Section X, Article X, numbered clauses, ALL CAPS headings, etc.)
2. **BEAVER hybrid scoring**: Combine sentence-transformer cosine similarity (semantic) with Inverse Term Frequency (lexical) using fusion weight lambda=0.6
3. **Preamble boosting**: Always include the contract preamble for metadata clause types (Document Name, Parties, Agreement Date, Effective Date)
4. **PAVE validation**: Second LLM call validates whether the draft extraction genuinely matches the target clause type (filters false positives)
5. **Impossibility calibration**: Per-clause-type impossibility rates from training data inform the extraction prompt
6. **Verbatim span matching**: Multi-strategy post-processing to verify extracted text exists in the original contract

### Why this fits the data:
- Contracts are ~12K tokens with scattered evidence -- section selection is critical
- 70% impossible rate means false positive control is the biggest lever for F1
- Hybrid scoring captures both semantic relevance and exact legal term matches
- PAVE validation acts as a second filter against hallucinated extractions

### What I deliberately did NOT change:
- Did not add hierarchical tree parsing (PAKTON) -- too complex, diminishing returns for 12K contracts
- Did not use DOUBLEDIPPER in-document few-shot -- adds latency and requires generating synthetic demos
- Did not add a separate abstention classifier -- the PAVE validation step already handles this
- Kept single-pass extraction (no iterative refinement) -- the retrieval step already focuses the context

## Paper Citations
- [1] BEAVER: A Training-Free Hierarchical Prompt Compression Method via Structure-Aware Page Selection (2026) -- arxiv:2603.19635
- [2] PAVE: Premise-Aware Validation and Editing (2026) -- arxiv:2603.20673
- [3] Legal-DC: Benchmarking Retrieval-Augmented Generation for Legal Documents (2026) -- arxiv:2603.11772
- [4] Sufficient Context: A New Lens on Retrieval Augmented Generation Systems (2024) -- arxiv:2411.06037
