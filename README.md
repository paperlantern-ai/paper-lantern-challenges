# Paper Lantern Challenges

Coding challenges for AI agents. Each challenge is a well-defined problem with a clear metric — your agent solves it, gets scored, and you compare results.

The twist: agents with access to [Paper Lantern MCP tools](https://paperlantern.ai/code) (research-backed CS techniques delivered via MCP) tend to make better decisions. Run the same challenge with and without Paper Lantern MCP tools, see the difference.

## See Results

Results are committed to the repo. No API keys needed to see them:

```bash
git clone https://github.com/paperlantern-ai/paper-lantern-challenges.git
cd paper-lantern-challenges
uv sync
uv run python run.py compare classification
```

Each submission includes `approach.md` documenting the strategy, key decisions, and (for `with_pl`) the research papers that informed the solution.

## Challenges

| Challenge | Domain | Metric | Baseline | With PL | Delta |
|-----------|--------|--------|----------|---------|-------|
| [Extreme Product Classification](experiments/classification/) | E-commerce | Hierarchical Accuracy | TBD | TBD | TBD |
| [Summary Quality Evaluation](experiments/summeval/) | Content QA | Avg Spearman Correlation | TBD | TBD | TBD |
| [Few-Shot Example Selection](experiments/few_shot/) (cfpb) | Finance | Macro-F1 | TBD | TBD | TBD |
| [Few-Shot Example Selection](experiments/few_shot/) (cwe) | Security | Macro-F1 | TBD | TBD | TBD |

## Re-Run It Yourself

Want to verify? Run the same process we used to create the committed submissions:

```bash
# 1. Setup
uv run python run.py setup classification

# 2. Create a baseline submission (without Paper Lantern MCP tools)
cd experiments/classification
claude "Read prompts/baseline.md and follow the instructions."

# 3. Create a with_pl submission (with Paper Lantern MCP tools configured)
claude "Read prompts/with_pl.md and follow the instructions."

# 4. Run and evaluate
cd ../..
uv run python run.py run classification baseline
uv run python run.py run classification with_pl

# 5. Compare
uv run python run.py compare classification
```

For multi-dataset challenges (e.g., `few_shot`), each dataset is a separate agent session:

```bash
# Each dataset gets its own prompt and its own agent session
cd experiments/few_shot
claude "Read prompts/baseline_cfpb.md and follow the instructions."
claude "Read prompts/baseline_cwe.md and follow the instructions."

# Run + evaluate
cd ../..
uv run python run.py run few_shot baseline --dataset cfpb
uv run python run.py run few_shot baseline --dataset cwe
uv run python run.py compare few_shot
```

Using a different agent? Just point it at the prompt file — they're self-contained instructions.

The baseline and with_pl prompts are identical except for one section — `baseline` says "use your own knowledge," `with_pl` says "use Paper Lantern MCP tools to research first." Diff them yourself:

```bash
diff experiments/classification/prompts/baseline.md experiments/classification/prompts/with_pl.md
diff experiments/few_shot/prompts/baseline_cfpb.md experiments/few_shot/prompts/with_pl_cfpb.md
```

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **Claude Code** — the coding agent ([docs](https://docs.anthropic.com/en/docs/claude-code))
- **Gemini API key** — `export GEMINI_API_KEY=your_key` (for running classify.py)
- **Paper Lantern MCP tools** (for `with_pl` runs) — [setup instructions](https://paperlantern.ai/code)

## CLI Reference

```bash
uv run python run.py list                                          # Show available challenges
uv run python run.py setup <challenge>                             # Download data
uv run python run.py run <challenge> <submission>                  # Run + evaluate (all datasets)
uv run python run.py run <challenge> <submission> --dataset cfpb   # Run one dataset
uv run python run.py eval <challenge> <submission>                 # Evaluate only (no re-run)
uv run python run.py compare <challenge>                           # Side-by-side comparison
```

## Structure

Single-dataset challenges:

```
experiments/<challenge>/
├── CHALLENGE.md          # Problem description
├── evaluate.py           # Scoring script
├── setup.py              # Data download
├── starter/              # Starter code
├── prompts/
│   ├── baseline.md       # Prompt for agent without PL (the exact prompt we used)
│   └── with_pl.md        # Prompt for agent with PL (the exact prompt we used)
├── data/                 # Challenge data (after setup)
└── submissions/
    ├── baseline/
    │   ├── classify.py   # Code the agent wrote
    │   ├── predictions.jsonl
    │   └── approach.md   # Strategy, decisions, reasoning
    └── with_pl/
        ├── classify.py
        ├── predictions.jsonl
        └── approach.md   # Strategy, decisions, papers cited
```

Multi-dataset challenges (e.g., `few_shot`):

```
experiments/<challenge>/
├── CHALLENGE.md
├── evaluate.py
├── setup.py
├── starter/
├── prompts/
│   ├── baseline_cfpb.md  # One prompt per dataset per condition
│   ├── baseline_cwe.md
│   ├── with_pl_cfpb.md
│   └── with_pl_cwe.md
├── data/
│   ├── cfpb/             # Per-dataset data
│   │   ├── test_samples.jsonl
│   │   ├── pool.jsonl
│   │   └── labels.txt
│   └── cwe/
│       └── ...
└── submissions/
    ├── baseline/
    │   ├── cfpb/         # Per-dataset submissions
    │   │   ├── classify.py
    │   │   ├── predictions.jsonl
    │   │   └── approach.md
    │   └── cwe/
    │       └── ...
    └── with_pl/
        ├── cfpb/
        └── cwe/
```

## License

MIT
