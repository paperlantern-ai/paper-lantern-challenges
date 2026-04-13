<p align="center">
  <img src="paper_lantern_logo_no_name.png" alt="Paper Lantern" width="120">
</p>

# Paper Lantern Challenges

Nine coding-agent benchmarks, each solved twice by the same agent on the same LLM against the same data. The only variable: the `with_pl` run could call [Paper Lantern](https://paperlantern.ai/code) — an MCP server that searches CS research papers — before writing code.

A concrete example. On contract clause extraction, the baseline agent wrote a single-pass extractor: whole contract in, spans out. The `with_pl` agent searched the literature, came back with BEAVER (structure-aware section selection) and PAVE (premise-aware validation), then wrote a two-pass pipeline — retrieve the relevant sections with hybrid semantic+lexical scoring, extract, then validate with a second LLM call. Both agents' code is in the repo:

```bash
diff experiments/extraction_contracts/submissions/baseline/extract.py \
     experiments/extraction_contracts/submissions/with_pl/extract.py
```

Every experiment follows that pattern — two submissions per task, each with an `approach.md` the agent wrote itself explaining what it tried.

## Results

| Task | Baseline | With PL | What PL surfaced |
|---|---|---|---|
| [Contract extraction](experiments/extraction_contracts/) | 0.444 | **0.764** | BEAVER section selection ([2603.19635](https://arxiv.org/abs/2603.19635)) + PAVE validation ([2603.20673](https://arxiv.org/abs/2603.20673)) |
| [Schema extraction](experiments/extraction_schemas/) | 0.318 | **0.572** | Section-level decomposition + self-verification ([PARSE](https://arxiv.org/abs/2510.08623), [Deep Reflective Reasoning](https://arxiv.org/abs/2603.20435)) |
| [Test generation](experiments/test_generation/) | 0.625 | **0.870** | Mutation-aware prompting via AST analysis ([MuTAP](https://arxiv.org/abs/2308.16557), [MUTGEN](https://arxiv.org/abs/2506.02954)) |
| [Classification](experiments/classification/) | 0.505 | **0.666** | Hierarchical tree walk with retrieval ([2406.17534](https://arxiv.org/abs/2406.17534), [LLM-Select-P](https://arxiv.org/abs/2412.05137)) |
| [Few-shot selection](experiments/few_shot/) | 0.193 | **0.324** | MMR diversity + hierarchical parent-then-child prompting |
| [Text-to-SQL](experiments/text_to_sql/) | 0.650 | **0.690** | Self-consistency voting ([SQL-PaLM](https://arxiv.org/abs/2306.00739), [MCS-SQL](https://arxiv.org/abs/2405.07467)) |
| [Code review](experiments/code_review/) | 0.351 | **0.395** | Consensus aggregation — 3 passes, majority vote ([2509.01494](https://arxiv.org/abs/2509.01494)) |
| [LLM routing](experiments/routing/) | 0.744 | **0.761** | Embedding-enhanced confidence-aware routing ([CARGO](https://arxiv.org/abs/2509.14899)) |
| [Summary evaluation](experiments/summeval/) | 0.623 | **0.633** | Dimension-specific multi-pass ensemble ([HypoEval](https://arxiv.org/abs/2504.07174), [PAIRS](https://arxiv.org/abs/2403.16950)) |

Showing all 9 — the ones that barely moved are in here too.

## How we ran it

Each challenge has a train split (for the agent to study — few-shot examples, patterns, schemas) and a held-out test split it's scored on. The agent writes code, the runner executes that code against the test split, and `evaluate.py` produces the score. The agent never sees test labels, never runs the evaluator, and is told not to read it.

**Caveat:** each number is a single eval run on a single held-out split — no cross-validation, no reruns across seeds, test sets as small as 100 items. Treat the deltas as directional, and the pattern across 9 tasks as the headline, not any single row.

## What's in each experiment

```
experiments/<challenge>/
├── CHALLENGE.md          # Problem description, data, metric, constraints
├── prompts/
│   ├── baseline.md       # Exact prompt given to the baseline agent
│   └── with_pl.md        # Exact prompt given to the PL agent
├── starter/              # Minimal template the agent started from
├── evaluate.py           # Scoring script
├── setup.py              # Data download
├── data/                 # Challenge data (after setup)
└── submissions/
    ├── baseline/
    │   ├── *.py              # Code the agent wrote
    │   ├── predictions.jsonl
    │   └── approach.md       # What the agent tried, in its own words
    └── with_pl/
        ├── *.py
        ├── predictions.jsonl
        └── approach.md       # Same, plus the papers it pulled in
```

The `baseline.md` and `with_pl.md` prompts are identical except for one paragraph. Diff any pair:

```bash
diff experiments/classification/prompts/baseline.md experiments/classification/prompts/with_pl.md
```

## Reproduce

Submissions are committed — you can browse without running anything. To re-run a challenge end-to-end:

```bash
git clone https://github.com/paperlantern-ai/paper-lantern-challenges.git
cd paper-lantern-challenges
uv sync

uv run python run.py setup classification
cd experiments/classification
claude "Read prompts/baseline.md and follow the instructions."
claude "Read prompts/with_pl.md and follow the instructions."
cd ../..
uv run python run.py run classification baseline
uv run python run.py run classification with_pl
uv run python run.py compare classification
```

### Prerequisites

- **[uv](https://docs.astral.sh/uv/)** — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **[Claude Code](https://docs.anthropic.com/en/docs/claude-code)** — or any coding agent
- **Gemini API key** — `export GEMINI_API_KEY=your_key`
- **Paper Lantern** (for `with_pl` runs) — [setup instructions](https://paperlantern.ai/code)

### CLI

```bash
uv run python run.py list                                          # Show available challenges
uv run python run.py setup <challenge>                             # Download data
uv run python run.py run <challenge> <submission>                  # Run + evaluate
uv run python run.py run <challenge> <submission> --dataset cfpb   # Run one dataset
uv run python run.py eval <challenge> <submission>                 # Evaluate only
uv run python run.py compare <challenge>                           # Side-by-side comparison
```

## About Paper Lantern

[Paper Lantern](https://paperlantern.ai/code) is an MCP server for CS research. In these experiments the agents mostly used two tools: `explore_approaches` and `deep_dive`. A real exchange from the contract extraction run:

```
agent → explore_approaches
  "Extractive clause identification from long legal contracts:
   50 contracts (~12K tokens each), 20 clause types, span extraction
   with token-level F1. ~52-70% of pairs have no matching clause.
   Best LLM baselines get F1 0.39-0.48."

PL → (searched 119 papers, returned 5 approach families ranked by fit)
  1. BEAVER: Training-Free Prompt Compression via Structure-Aware
     Page Selection — RESEARCH_NOVEL, GOOD_FIT, HIGH impact
  2. Domain-Aware Query Operators (Halo) — PARTIAL_FIT
  3. Hierarchical Retrieval & Chunking (PAKTON) — GOOD_FIT
  4. Self-Reflection / Abstention Loop (Legal-DC) — GOOD_FIT
  5. In-Document Few-Shot Recycling (DOUBLEDIPPER) — PARTIAL_FIT

agent → deep_dive("BEAVER")

PL → implementation recipe: hybrid scoring
     λ·cosine_similarity + (1−λ)·lexical_ITF, λ=0.7 default but
     legal domain benefits from more lexical weight (λ=0.6),
     sentence-level smoothing to avoid cutting clauses.
```

From there the agent wrote the extractor. The full transcript-style breakdown for each challenge lives in `submissions/with_pl/approach.md`.

Works with any MCP client (Claude Code, Cursor, Windsurf, Copilot, Cline, Claude.ai, ChatGPT):

```bash
claude mcp add paper-lantern --transport sse https://mcp.paperlantern.ai/sse
```

More at [code.paperlantern.ai](https://paperlantern.ai/code).

## License

MIT
