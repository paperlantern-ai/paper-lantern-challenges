# Baseline Approach: Text-to-SQL

## Strategy

Few-shot prompting with Gemini Flash 3 using carefully selected examples and detailed instructions.

## Key Design Decisions

1. **Few-shot examples (5)**: Selected diverse examples covering simple WHERE filters, GROUP BY aggregations, multi-table JOINs, subqueries (percentage calculations), and correlated subqueries. Kept examples short to minimize token usage.

2. **Detailed system prompt**: Included SQLite-specific rules (e.g., use 100.0 for decimal division), instructions to preserve column name casing, and step-by-step reasoning guidance.

3. **Temperature 0**: Deterministic outputs for reproducibility.

4. **Robust SQL extraction**: Multi-pattern regex to extract SQL from code blocks, with fallback to detecting SQL statement keywords directly.

5. **Batch processing**: Used `generate_batch` with 8 concurrent workers for faster execution.

6. **Resume support**: Skips already-predicted IDs on restart.

## Alternatives Considered

- **Zero-shot only**: Simpler but loses the benefit of showing the model expected output format and patterns.
- **Dynamic few-shot selection**: Selecting examples similar to each test question (e.g., by schema complexity or SQL pattern). Would be more accurate but adds complexity and token cost.
- **Self-consistency / majority voting**: Generate multiple SQL candidates and pick the most common one. Better accuracy but 3-5x cost.
- **Chain-of-thought with verification**: Generate SQL, then ask the model to verify/fix it. Better but doubles cost.
