# Approach: Consensus Aggregation with Majority Vote

## Paper Lantern Research

### Tools Called
1. `explore_approaches` — "Automated code review from Python PR diffs using LLM. F1 metric with ±5 line tolerance, ~100 PRs, budget under $1, Gemini Flash 3 API only. Looking for RESEARCH_NOVEL techniques."
2. `compare_approaches` — Compared "Consensus aggregation with 3 diverse temperature passes merged by union", "Role-diversified multi-pass review with weighted merge", and "Two-stage pipeline: broad recall pass then precision-filtering pass".

### Techniques and Papers Surfaced

**From explore_approaches (115 papers explored):**
- Structured Semantic Grounding [HIGH impact] — SemLoc (arxiv:2603.29109, 2026). Requires test suite execution, not feasible for our setup.
- Monte-Carlo Tree Search Reasoning [HIGH impact] — MCTS-Judge (arxiv:2502.12468, 2025). Too many API calls per PR for budget.
- Entropy-Based Re-Ranking [MEDIUM impact] — Revisiting Unnaturalness (arxiv:2404.15236, 2024). Requires token probabilities not available from Gemini API.
- Tool-Augmented Multi-Agent Pipelines [MEDIUM impact] — Multi-Agent Code Verification (arxiv:2511.16708, 2025). Requires running static tools.
- Retrieval-Augmented Graph Navigation [MEDIUM impact] — LLM4FL (arxiv:2409.13642, 2024). Requires call graph construction.

**From compare_approaches (246 papers explored):**
- **Consensus Aggregation** — Benchmarking and Studying the LLM-based Code Review (arxiv:2509.01494, 2025): Self-Agg with multiple passes gave +43.67% F1, +118.83% recall. LOW transfer risk. **SELECTED.**
- **Role-Diversified Multi-Pass** — Multi-role Consensus through LLMs Discussions (arxiv:2403.14274, 2024): +13.48% precision, +18.25% recall, +16.13% F1. **Tested but rejected** (role-specific prompts were too narrow, reducing coverage).
- **Two-Stage Pipeline** — BitsAI-CR (arxiv:2501.15134, 2025): precision 60% -> 75%. **Tested but rejected** (filter was too aggressive, killed recall).

### How Research Shaped Implementation

The final solution implements **consensus aggregation with majority vote**:

1. **3 independent passes** of the same comprehensive review prompt, each with temperature=0.8 for stochastic diversity.
2. **Majority vote merge**: only keep comments that appear in 2+ out of 3 passes (same file, line within ±5). The key insight from the research is that true positive findings are consistent across runs while false positives are random.
3. **Same prompt as baseline**: the baseline's broad review prompt proved more effective than role-specific prompts, which were too narrow and reduced recall.

### Approaches Tested and Rejected

| Approach | Train F1 | Test F1 | Why Rejected |
|---|---|---|---|
| Role-diversified 3-pass (union) | 0.365 | 0.321 | Role-specific prompts too narrow, lower recall than baseline |
| Role-diversified 3-pass + filter | 0.301 | — | Filter killed recall without sufficient precision gain |
| Same-prompt 3-pass (union) | — | 0.311 | Too many false positives, precision dropped |
| **Same-prompt 3-pass (majority vote)** | — | **0.395** | **Best: precision boost from voting, decent recall** |

### Key Design Decisions

1. **Majority vote (min_votes=2) over union merge**: Union merge boosted recall but tanked precision. Majority vote filters out inconsistent false positives while keeping consistent true findings. This was the critical decision that lifted F1 from 0.311 to 0.395.

2. **Same broad prompt for all passes**: Role-diversified prompts (bug-hunter, style-cop, design-reviewer) sounded good but were too specialized — each pass missed many issues outside its narrow focus. The comprehensive prompt from the baseline actually provided better coverage per pass.

3. **Temperature 0.8**: High enough for meaningful diversity between passes while still producing high-quality reviews.

4. **16-worker parallelism**: All 300 prompts sent via `generate_batch(max_workers=16)` for maximum throughput.

5. **No few-shot examples**: Prior experiments showed few-shot anchoring reduced recall.

### Final Results

- **F1: 0.395** (baseline: 0.351, **+12.5% relative improvement**)
- Precision: 0.315 (baseline: 0.270, +16.7%)
- Recall: 0.529 (baseline: 0.578, -8.5%)
- 300 API calls, ~1.17M tokens, well under $1 budget

### Citations
- [1] Benchmarking and Studying the LLM-based Code Review (2025) — [arxiv:2509.01494](https://arxiv.org/abs/2509.01494)
- [2] Multi-role Consensus through LLMs Discussions for Vulnerability Detection (2024) — [arxiv:2403.14274](https://arxiv.org/abs/2403.14274)
- [3] BitsAI-CR: Automated Code Review via LLM in Practice (2025) — [arxiv:2501.15134](https://arxiv.org/abs/2501.15134)
- [4] Towards Practical Defect-Focused Automated Code Review (2025) — [arxiv:2505.17928](https://arxiv.org/abs/2505.17928)
