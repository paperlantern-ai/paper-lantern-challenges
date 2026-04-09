# Approach: Single-Pass LLM Code Review

## Strategy

Send each PR's full diff to Gemini Flash 3 with a carefully crafted code review prompt. The model acts as an experienced code reviewer, identifying specific issues in the added/modified code and returning structured JSON with file paths, line numbers, and comments.

## Why This Approach

- **Simplicity**: A single well-crafted prompt per PR is the most cost-effective approach
- **Leverages LLM strength**: Code review is a natural language understanding task where LLMs excel — understanding context, naming conventions, code patterns, and common pitfalls
- **Structured output**: Requesting JSON array output makes parsing straightforward and reliable

## Key Design Decisions

1. **Single-pass review**: One API call per PR rather than multi-pass (e.g., file-by-file analysis). This keeps costs low and avoids fragmented context.

2. **Prompt engineering for precision**: The prompt explicitly instructs the model to be selective and avoid speculative concerns. This is crucial because precision is penalized — false positives hurt F1.

3. **Specific issue categories**: The prompt enumerates concrete issue types (naming, bugs, redundancy, imports, stale comments) rather than abstract guidance, helping the model focus on patterns that human reviewers actually flag.

4. **Line number calculation guidance**: Explicit instructions on how to compute new-side line numbers from @@ hunk headers, since accurate line numbers are critical for matching (±5 line tolerance).

5. **Resume support**: Incremental output with skip-on-restart to handle interruptions without re-doing API calls.

6. **Robust JSON parsing**: Handles markdown code fences, trailing commas, and other common LLM output quirks.

## Alternatives Considered

- **Multi-pass review**: First identify files of interest, then review each file individually. More expensive and fragments context.
- **Few-shot examples**: Including reference review examples in the prompt. Risk of overfitting to training patterns and significantly increases token cost.
- **Diff parsing + targeted review**: Parse the diff to extract only changed lines and review those. Loses surrounding context that's important for understanding intent.
- **Ensemble / voting**: Multiple API calls per PR with consensus. Too expensive given the cost constraint.
