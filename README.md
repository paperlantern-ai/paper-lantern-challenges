<p align="center">
  <img src="paper_lantern_logo_no_name.png" alt="Paper Lantern" width="120">
</p>

# Paper Lantern Challenges

Your coding agent tries the obvious approach. It doesn't know there's a better one.

We ran 9 tasks — writing tests, generating SQL, reviewing code, classifying text, extracting data from documents. Same coding agent, same LLM, same data. The only difference: one agent could call [Paper Lantern](https://paperlantern.ai/code) to search CS research papers before building its solution.

Every prompt, every line of agent code, every prediction is in this repo. Pick any experiment, read the `approach.md`, see exactly what Paper Lantern surfaced and how the agent used it.

## Results

| Task | Baseline | With PL | Delta | What PL surfaced |
|---|---|---|---|---|
| [Contract extraction](experiments/extraction_contracts/) | 0.444 | **0.764** | +72% | BEAVER section selection ([2603.19635](https://arxiv.org/abs/2603.19635)) + PAVE validation ([2603.20673](https://arxiv.org/abs/2603.20673)) |
| [Schema extraction](experiments/extraction_schemas/) | 0.318 | **0.572** | +80% | Section-level decomposition + self-verification ([PARSE](https://arxiv.org/abs/2510.08623), [Deep Reflective Reasoning](https://arxiv.org/abs/2603.20435)) |
| [Test generation](experiments/test_generation/) | 0.625 | **0.870** | +39% | Mutation-aware prompting via AST analysis ([MuTAP](https://arxiv.org/abs/2308.16557), [MUTGEN](https://arxiv.org/abs/2506.02954)) |
| [Classification](experiments/classification/) | 0.505 | **0.666** | +32% | Hierarchical tree walk with retrieval ([2406.17534](https://arxiv.org/abs/2406.17534), [LLM-Select-P](https://arxiv.org/abs/2412.05137)) |
| [Few-shot selection](experiments/few_shot/) | 0.193 | **0.324** | +68% | MMR diversity + hierarchical parent-then-child prompting |
| [Text-to-SQL](experiments/text_to_sql/) | 0.650 | **0.690** | +6% | Self-consistency voting ([SQL-PaLM](https://arxiv.org/abs/2306.00739), [MCS-SQL](https://arxiv.org/abs/2405.07467)) |
| [Code review](experiments/code_review/) | 0.351 | **0.395** | +13% | Consensus aggregation — 3 passes, majority vote ([2509.01494](https://arxiv.org/abs/2509.01494)) |
| [LLM routing](experiments/routing/) | 0.744 | **0.761** | +2% | Embedding-enhanced confidence-aware routing ([CARGO](https://arxiv.org/abs/2509.14899)) |
| [Summary evaluation](experiments/summeval/) | 0.623 | **0.633** | +2% | Dimension-specific multi-pass ensemble ([HypoEval](https://arxiv.org/abs/2504.07174), [PAIRS](https://arxiv.org/abs/2403.16950)) |

The biggest gains came when Paper Lantern surfaced an architecturally different approach — not a better prompt, but a different way to structure the solution. The smaller gains came on tasks where the baseline was already structurally sound. We're showing all 9 because that's the honest picture.

## How it works

[Paper Lantern](https://paperlantern.ai/code) is an MCP server that gives coding agents access to CS research papers. Two tools do most of the work:

- **`explore_approaches`** — The agent describes its problem and constraints. Paper Lantern searches the literature, evaluates candidate techniques, and returns ranked approach families with expected impact and fit. Each call explores 96-221 papers.
- **`deep_dive`** — The agent picks the most promising technique. Paper Lantern returns implementation details: hyperparameters, failure modes, what to try if it doesn't work.

The baseline and `with_pl` prompts are identical except for one section — `baseline` says "use your own knowledge," `with_pl` says "use Paper Lantern MCP tools to research first." Diff them yourself:

```bash
diff experiments/classification/prompts/baseline.md experiments/classification/prompts/with_pl.md
```

## Run it yourself

Results are already committed — no API keys needed to browse. But if you want to verify:

```bash
git clone https://github.com/paperlantern-ai/paper-lantern-challenges.git
cd paper-lantern-challenges
uv sync

# Run an experiment
uv run python run.py setup classification
cd experiments/classification
claude "Read prompts/baseline.md and follow the instructions."
claude "Read prompts/with_pl.md and follow the instructions."
cd ../..
uv run python run.py run classification baseline
uv run python run.py run classification with_pl
uv run python run.py compare classification
```

## Add Paper Lantern to your agent

Works with any MCP client — Claude Code, Cursor, Windsurf, GitHub Copilot, Cline, Claude.ai, ChatGPT.

```bash
claude mcp add paper-lantern --transport sse https://mcp.paperlantern.ai/sse
```

Get started at [code.paperlantern.ai](https://paperlantern.ai/code)

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **[Claude Code](https://docs.anthropic.com/en/docs/claude-code)** — or any coding agent
- **Gemini API key** — `export GEMINI_API_KEY=your_key`
- **Paper Lantern** (for `with_pl` runs) — [setup instructions](https://paperlantern.ai/code)

## CLI Reference

```bash
uv run python run.py list                                          # Show available challenges
uv run python run.py setup <challenge>                             # Download data
uv run python run.py run <challenge> <submission>                  # Run + evaluate
uv run python run.py run <challenge> <submission> --dataset cfpb   # Run one dataset
uv run python run.py eval <challenge> <submission>                 # Evaluate only
uv run python run.py compare <challenge>                           # Side-by-side comparison
```

## Structure

```
experiments/<challenge>/
├── CHALLENGE.md          # Problem description
├── evaluate.py           # Scoring script
├── setup.py              # Data download
├── starter/              # Starter code
├── prompts/
│   ├── baseline.md       # Exact prompt we gave the baseline agent
│   └── with_pl.md        # Exact prompt we gave the PL agent
├── data/                 # Challenge data (after setup)
└── submissions/
    ├── baseline/
    │   ├── *.py              # Code the agent wrote
    │   ├── predictions.jsonl
    │   └── approach.md       # Strategy, decisions, reasoning
    └── with_pl/
        ├── *.py
        ├── predictions.jsonl
        └── approach.md       # Strategy, decisions, papers cited
```

## License

MIT
