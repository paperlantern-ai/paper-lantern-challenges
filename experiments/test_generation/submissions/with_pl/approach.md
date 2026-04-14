# Approach: Mutation-Aware Test Generation with Explicit Mutant Enumeration

## Paper Lantern Research

### Tools Called
1. **`explore_approaches`** - Query: "Generating Python unit tests that maximize mutation score (killing code mutants). Given 37 Python functions, need to generate tests that detect small code changes like swapping < to <=, changing 0 to 1, negating conditions."
   - Constraints: "Using Gemini Flash 3 LLM for generation (prompt-only, no code execution feedback). Budget under $1 total. 37 functions with 635 total mutants."

2. **`deep_dive`** - Technique: "Path-constraint prompting combined with mutation-aware test generation: statically analyzing Python function code to extract branch conditions, boundary values, and operator usage, then prompting an LLM to generate tests that specifically target each branch path and each potential mutation point"

### Techniques and Papers Surfaced
- **Code-Aware Prompting** [arxiv:2402.00097] - Extracting path constraints from code and prompting per-path tests. Reported 2x coverage improvement.
- **MuTAP** [arxiv:2308.16557] - Mutation-guided iterative test generation achieving 93.57% mutation score on synthetic bugs.
- **MUTGEN** [arxiv:2506.02954] - Mutation-guided unit test generation reaching 89.5% mutation score.
- **Few-Shot Prompting for Tests** [arxiv:2602.12256] - Retrieval-based few-shot examples improve test quality.
- **Multi-Agent Test Generation** [arxiv:2506.02943] - Role decomposition reduces hallucinations and syntax errors.
- **Property-Based Oracle Generation** [arxiv:2307.04346] - Two-stage prompting for property extraction and assertion.

### How Research Shaped Implementation

The key insight from the research was that **explicit mutation enumeration** dramatically outperforms generic "write good tests" prompting. MuTAP showed that feeding specific mutant descriptions to the LLM yields far higher kill rates than asking for general coverage. However, MuTAP requires actual code execution as feedback, which we cannot do.

Our adaptation: instead of running mutations and feeding back results, we **statically enumerate all possible mutants** using AST analysis (inspired by Code-Aware Prompting's path-constraint extraction) and include the full mutant list in the prompt. This gives the model the same information MuTAP would provide after a mutation run, but without needing execution.

## Key Design Choices

### 1. Static Mutant Enumeration via AST
We walk the Python AST to enumerate specific mutations:
- Comparison operator swaps (< to <=, == to !=, etc.)
- Boolean operator swaps (and to or)
- Numeric literal shifts (0->1, n->n+1, n->n-1)
- Arithmetic operator swaps (+<->-, *<->/)
- Condition negations
- Return value mutations (True->False, None->0)

Each mutant gets a natural-language description like "Change < to <= in `len(parts) != 4`".

### 2. Multi-Pass Generation
- **Pass 1 (temp=0)**: Mutant-targeted prompt listing all enumerated mutants
- **Pass 2 (temp=0.3)**: General coverage prompt for branch/edge case diversity
- **Pass 3 (temp=0.5)**: Diverse mutant-targeted prompt (same mutants, different temperature)
- **Pass 4**: Retry pass for functions with <15 tests

### 3. Why This Works
- Explicit mutant descriptions tell the model exactly what boundary value to test
- Multi-pass with different temperatures catches different subsets of mutations
- The merge/dedup step combines complementary test suites
- Higher temperatures in later passes add diversity without losing the targeted nature

## Paper Citations
- [1] Code-Aware Prompting: A study of Coverage Guided Test Generation in Regression Setting using LLM (2024) - arxiv:2402.00097
- [2] Effective Test Generation Using Pre-trained Large Language Models and Mutation Testing (2023) - arxiv:2308.16557
- [3] Mutation-Guided Unit Test Generation with a Large Language Model (2025) - arxiv:2506.02954
- [4] Automated Test Suite Enhancement Using Large Language Models with Few-Shot Prompting (2026) - arxiv:2602.12256
- [5] Hallucination to Consensus: Multi-Agent LLMs for End-to-End Test Generation (2025) - arxiv:2506.02943
- [6] Can Large Language Models Write Good Property-Based Tests? (2023) - arxiv:2307.04346
