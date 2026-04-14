# Baseline Approach

## Strategy

Single-pass LLM-as-judge using Gemini Flash 3 with a carefully calibrated rubric prompt. Each summary is evaluated in one API call that scores all four dimensions simultaneously.

## Key Design Decisions

1. **Calibrated rubrics with distribution priors**: The prompt includes calibration guidelines that reflect the actual score distributions observed in training data. For example, consistency and fluency are heavily skewed toward 5.0 (~85% of summaries), so the prompt explicitly notes this to prevent the model from being overly critical on these dimensions.

2. **Reference summary comparison**: The prompt includes up to 5 reference summaries to help the model calibrate relevance scores by comparing what information other summaries chose to include.

3. **Structured output format**: Scores are extracted via regex from a fixed `SCORES: coherence=X, consistency=X, fluency=X, relevance=X` format, with a retry mechanism if parsing fails.

4. **Safety block handling**: Some news articles trigger Gemini's safety filters. These are handled gracefully with default scores matching the population means (coherence=3.0, consistency=5.0, fluency=5.0, relevance=3.5).

5. **Incremental saving**: Results are appended to the output file as they're produced, allowing resumption on interruption.

## Alternatives Considered

- **Separate calls per dimension**: Would allow more focused evaluation but 4x the API cost. The single-call approach proved sufficient.
- **Few-shot examples**: Could help calibration but would significantly increase token usage per call.
- **Multi-pass with aggregation**: Multiple evaluations per summary averaged together for stability. Too costly for baseline.
