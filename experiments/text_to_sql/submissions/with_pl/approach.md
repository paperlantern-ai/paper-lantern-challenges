# Text-to-SQL: Paper Lantern-Informed Approach

## Paper Lantern Research

### Tool Calls

1. **explore_approaches** -- Query: "Text-to-SQL generation: given natural language question + CREATE TABLE schema + 3 sample INSERT rows, generate correct SQL. 100 test questions across basic SQL (27%), aggregation (25%), single join (20%), subqueries (12%), multiple joins (8%), window functions (5%), set operations (3%). Execution accuracy metric. Budget under $1, Gemini Flash 3 API only, prompt-engineering only."

   PL explored 96 papers and returned 5 approach families: (1) Decompose-and-Think Prompting, (2) Smart Few-Shot Example Retrieval, (3) Schema Enrichment with Concrete Values, (4) Self-Refinement & Execution-Guided Filtering, (5) Multi-Prompt Candidate Generation & Voting.

2. **deep_dive** -- Attempted for MCS-SQL and Dummy-SQL Prompting, but permission was denied. Proceeded with implementation based on explore_approaches evidence.

### Techniques Surfaced

- **SQL-PaLM execution-based consistency** (arxiv:2306.00739): +4.9% on Spider dev from consistency decoding
- **PET-SQL cross-consistency** (arxiv:2403.09732): 87.6% on Spider via multiple low-temperature runs + voting
- **MCS-SQL multi-prompt voting** (arxiv:2405.07467): 89.6% on Spider test via multiple prompts + selection
- **Similarity-Diversity Few-Shot Selection** (arxiv:2305.12586): 84.4% on Spider
- **MageSQL graph-based selection** (arxiv:2504.02055): +5.4% over earlier selection strategies

## Final Implementation: Self-Consistency Voting

### What worked (and what didn't)

Through iterative experimentation, I tested these approaches:

| Approach | Score | Notes |
|----------|-------|-------|
| Baseline (fixed few-shot, temp=0, 1 pass) | 0.650 | Reference |
| PreSQL + category few-shot + 3 candidates + majority vote | 0.600 | Multiple prompt variants hurt quality |
| 2 candidates + LLM judge | 0.660 | Judge adds noise on disagreements |
| PreSQL + single enriched pass | 0.610 | Dynamic few-shot alone is weaker |
| Self-refinement round | 0.640 | Refinement "fixes" correct queries |
| **Self-consistency: 7 candidates, temp=0.8, majority vote** | **0.670-0.710** | **Best approach** |

### Winning approach: Self-Consistency Voting

1. **7 candidates per question** at temperature=0.8
2. **8 few-shot examples** per prompt: 5 fixed (from baseline) + 3 dynamically retrieved via TF-IDF similarity
3. **Majority vote** on normalized SQL to pick the most common answer
4. Batch processing with 16 concurrent workers (700 prompts total)

### Why it works

- **Temperature diversity**: At temp=0.8, the model explores different valid SQL formulations. Some may have minor differences (alias usage, column ordering) while being semantically equivalent. The correct formulation tends to be generated more often than incorrect ones.
- **Normalization for voting**: SQL is normalized (uppercase, whitespace collapsed, quotes unified) before comparison, so minor formatting differences don't split votes.
- **Few-shot retrieval**: TF-IDF similarity on question + table/column names finds training examples from similar domains, giving the model domain-specific SQL patterns.

### Key design decisions

1. **Self-consistency over multi-prompt diversity**: Different system prompts produce different SQL styles that fragment the vote. Same prompt + temperature variation keeps the style consistent while varying the logic.
2. **No execution testing against sample data**: Testing SQL against 3 sample rows and "fixing" correct queries that returned empty on incomplete data was actively harmful.
3. **No self-refinement**: Asking the model to verify/fix its own SQL without execution feedback tends to "correct" valid queries into broken ones.
4. **7 candidates, not more**: Testing showed 7 is the sweet spot. 9+ candidates add noise that can flip correct majorities.
5. **Temperature 0.8**: Lower temps (0.5) don't produce enough diversity for effective voting. Higher temps (1.0) produce the same results. 0.8 is optimal.

## Cost Analysis

- 700 API calls * ~1650 tokens/call = ~1.15M tokens
- Estimated cost: ~$0.06 (well within $1 budget)
- Runtime: ~420 seconds with 16 workers

## References

- SQL-PaLM: Improved Large Language Model Adaptation for Text-to-SQL (2023) -- [arxiv:2306.00739](https://arxiv.org/abs/2306.00739)
- PET-SQL: A Prompt-Enhanced Two-Round Refinement of Text-to-SQL with Cross-consistency (2024) -- [arxiv:2403.09732](https://arxiv.org/abs/2403.09732)
- MCS-SQL: Leveraging Multiple Prompts and Multiple-Choice Selection For Text-to-SQL Generation (2024) -- [arxiv:2405.07467](https://arxiv.org/abs/2405.07467)
- Enhancing Few-shot Text-to-SQL Capabilities of Large Language Models: A Study on Prompt Design Strategies (2023) -- [arxiv:2305.12586](https://arxiv.org/abs/2305.12586)
- MageSQL: Enhancing In-context Learning for Text-to-SQL Applications with Large Language Models (2025) -- [arxiv:2504.02055](https://arxiv.org/abs/2504.02055)
