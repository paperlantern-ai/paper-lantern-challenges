# Baseline Approach: Contract Clause Extraction

## Training Data Patterns

- **Highly variable impossible rates**: Document Name (0%) and Parties (0%) are almost always present, while Liquidated Damages (79%) and Rofr/Rofo/Rofn (68%) are frequently absent.
- **Answer lengths vary widely**: Document Name averages 29 chars, while Non-Compete averages 454 chars and License Grant averages 439 chars.
- **All training examples are single-answer**: Each present clause has exactly one gold answer span.
- **Contracts range from ~11K to ~54K chars** in size.

## Extraction Strategy

Single-pass LLM extraction enhanced with:

1. **Few-shot examples from training data**: For each clause type, I select 3 representative examples (short, medium, long spans) to show the model what successful extractions look like. This grounds the model in the expected format and length.

2. **Clause-specific impossible rate priors**: The prompt includes a calibration note when a clause type is frequently absent (>60% impossible) or almost always present (<15% impossible). This helps the model avoid false positives on rare clause types and false negatives on common ones.

3. **Explicit verbatim extraction instructions**: The prompt emphasizes character-for-character copying and warns against paraphrasing, summarizing, or combining text from different sections.

## Impossible/Present Classification

The model decides present vs impossible based on:
- The contract text itself (primary signal)
- A calibration note reflecting the training data base rate for that clause type
- Seeing examples of what the clause type looks like in other contracts

When the clause type is frequently absent (e.g., Liquidated Damages at 79%), the prompt notes this and asks for "clear, explicit language" before extracting.

## Long Contracts and Scattered Evidence

This baseline sends the full contract text in a single prompt. Gemini Flash 3 has a large enough context window to handle contracts up to ~54K chars. The tradeoff is simplicity over potential gains from chunking or retrieval approaches.

## Alternatives Considered

- **Chunking + retrieval**: Split contracts into sections, use embedding similarity to find relevant chunks, then extract. More complex but could improve precision on long contracts. Not used here to keep the baseline simple.
- **Two-pass (classify then extract)**: First determine if the clause exists, then extract only if present. Could reduce false positives but adds API cost and latency.
- **Multi-clause batching**: Extract all 20 clause types in one prompt per contract. Saves tokens but risks cross-contamination between clause types.
- **Verification pass**: After extraction, verify the extracted text actually appears in the contract. Would catch paraphrasing errors but adds cost.
