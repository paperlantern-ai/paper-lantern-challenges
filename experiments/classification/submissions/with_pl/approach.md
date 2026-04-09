# Approach: Retrieval-Augmented Hierarchical Classification

## Paper Lantern Research

### Tools Called
1. **explore_approaches** - "Hierarchical text classification into a large taxonomy (12,000+ categories) using an LLM"
   - Surveyed 119 papers, returned 6 approach families
2. **deep_dive** - "Retrieval-augmented hierarchical top-down classification with few-shot examples"
   - Investigated 76 papers, returned detailed implementation recipe

### Techniques and Papers Surfaced
- **Retrieval-style In-Context Learning for Few-shot HTC** (2024, arxiv:2406.17534) - Layer-by-layer retrieval-augmented prompting with dense vector retrieval for example selection
- **LLM-Select-P** (2024, arxiv:2412.05137) - Bi-encoder retrieval + LLM binary decision for hierarchical multi-label classification
- **IReRa** (2024, arxiv:2401.12178) - Infer-Retrieve-Rerank modular pipeline for extreme multi-label classification
- **KG-HTC** (2025, arxiv:2505.05583) - Knowledge graph guided retrieval-augmented generation
- **FEAST** (2026, arxiv:2603.03176) - Retrieval-augmented multi-hierarchical food classification

### How Research Shaped Implementation
The research strongly favored retrieval-augmented approaches over pure top-down classification. Key insights:
1. Dense retrieval of similar labeled examples (K=3-5) provides 10-30% absolute improvement over vanilla prompting
2. Filtering retrieved examples by parent node at each level prevents irrelevant demonstrations
3. A two-phase approach (direct retrieval-based prediction + hierarchical fallback) captures both exact matches and novel categories

## Design Decisions

### Two-Phase Architecture
1. **Phase 1 - Retrieval-based direct prediction**: Embed products with sentence-transformers (all-MiniLM-L6-v2), retrieve top-15 similar training examples, show their categories to the LLM, and ask it to predict the full path directly. This works well when the test product closely matches a training example.
2. **Phase 2 - Hierarchical top-down with few-shot**: If Phase 1 produces an invalid path, walk the taxonomy tree level-by-level. At each node, filter retrieved examples to those passing through the current node and show them as few-shot demonstrations alongside the candidate children.

### Key Parameters (from research)
- K=15 retrieved examples (larger pool for filtering at each level)
- 5 few-shot examples per prompt (filtered by current node)
- Temperature=0 for deterministic output
- Description truncated to 500 chars to stay within token budget
- Path validation against the full taxonomy

### Efficiency
- Single API call in Phase 1 (covers ~60-70% of products)
- Multiple calls only needed for Phase 2 fallback
- CPU-only sentence-transformers for embedding (no GPU required)
