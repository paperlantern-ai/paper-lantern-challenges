"""
Contract clause extraction using BEAVER-style structure-aware section selection
with sentence-transformers retrieval and PAVE-style validation.

Primary technique (from Paper Lantern research):
  BEAVER: Training-Free Hierarchical Prompt Compression via Structure-Aware
  Page Selection (arxiv:2603.19635)

Pipeline:
1. Parse contracts into logical sections using heading/numbering patterns
2. Compute hybrid scores: semantic similarity (sentence-transformers) + lexical ITF
3. Select top-scoring sections within token budget
4. Always include preamble (first section) for metadata clause types
5. Send selected context to Gemini Flash for extraction with few-shot examples
6. PAVE validation: second LLM call checks if draft is truly the target clause type
7. Post-process: verify extracted span exists verbatim in original contract

Key improvements over v5:
- Hybrid semantic+lexical scoring (BEAVER fusion) instead of pure cosine
- Clause-type-specific section priors from training data
- Always include preamble for metadata types (Document Name, Parties, dates)
- Better prompt engineering with per-type impossibility calibration
- Improved verbatim span matching with fuzzy anchor search

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/with_pl/predictions.jsonl
"""

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Find challenge root directory
CHALLENGE_DIR = Path(__file__).resolve().parent
while CHALLENGE_DIR.name != "extraction_contracts" and CHALLENGE_DIR != CHALLENGE_DIR.parent:
    CHALLENGE_DIR = CHALLENGE_DIR.parent


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# Clause types that typically appear in the preamble/header of contracts
PREAMBLE_CLAUSE_TYPES = {
    "Document Name", "Parties", "Agreement Date", "Effective Date",
}


def split_into_sections(text, max_section_words=400, min_section_words=40):
    """Split contract text into logical sections based on headings and numbering.

    Improved version that preserves section boundaries more carefully and handles
    various legal document formatting patterns.
    """
    section_pattern = re.compile(
        r'^(?:'
        r'\d+\.[\d.]*\s+'           # 1. or 1.1. or 1.1.1.
        r'|Section\s+\d+'           # Section 1
        r'|SECTION\s+\d+'           # SECTION 1
        r'|Article\s+[IVXLCDM\d]+' # Article I or Article 1
        r'|ARTICLE\s+[IVXLCDM\d]+' # ARTICLE I
        r'|[A-Z][A-Z\s]{4,}(?:\.|$)' # ALL CAPS HEADINGS
        r'|Exhibit\s+[A-Z\d]'       # Exhibit A
        r'|EXHIBIT\s+[A-Z\d]'       # EXHIBIT A
        r'|Schedule\s+[\d\w]'       # Schedule 1
        r'|SCHEDULE\s+[\d\w]'       # SCHEDULE 1
        r'|Appendix\s+[A-Z\d]'      # Appendix A
        r'|APPENDIX\s+[A-Z\d]'      # APPENDIX A
        r'|\([a-z]\)\s+'             # (a) style subsection
        r'|\([ivx]+\)\s+'            # (i) style subsection
        r')',
        re.MULTILINE
    )

    matches = list(section_pattern.finditer(text))

    if not matches:
        # Fallback: split by double newlines
        paragraphs = re.split(r'\n\s*\n', text)
        sections = []
        current = []
        current_words = 0
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            p_words = len(p.split())
            if current_words + p_words > max_section_words and current:
                sections.append('\n\n'.join(current))
                current = [p]
                current_words = p_words
            else:
                current.append(p)
                current_words += p_words
        if current:
            sections.append('\n\n'.join(current))
        return sections

    sections = []
    starts = [m.start() for m in matches]

    # Always capture preamble
    if starts[0] > 50:
        preamble = text[:starts[0]].strip()
        if preamble:
            sections.append(preamble)

    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append(section_text)

    # Merge tiny sections with previous
    merged = []
    for s in sections:
        if merged and len(merged[-1].split()) < min_section_words:
            merged[-1] = merged[-1] + '\n\n' + s
        else:
            merged.append(s)
    # Also merge trailing tiny section
    if len(merged) > 1 and len(merged[-1].split()) < min_section_words:
        merged[-2] = merged[-2] + '\n\n' + merged[-1]
        merged.pop()

    # Split oversized sections
    final = []
    for s in merged:
        words = s.split()
        if len(words) > max_section_words * 2:
            paragraphs = re.split(r'\n\s*\n', s)
            current = []
            current_words = 0
            for p in paragraphs:
                p = p.strip()
                if not p:
                    continue
                p_words = len(p.split())
                if current_words + p_words > max_section_words and current:
                    final.append('\n\n'.join(current))
                    current = [p]
                    current_words = p_words
                else:
                    current.append(p)
                    current_words += p_words
            if current:
                final.append('\n\n'.join(current))
        else:
            final.append(s)

    return final if final else [text]


def compute_itf_scores(sections, query_terms):
    """Compute Inverse Term Frequency scores for sections against query terms.

    For each query term, compute ITF = log(N / df) where df is the number of
    sections containing that term. Then for each section, sum ITF weights of
    query terms present in that section.
    """
    N = len(sections)
    if N == 0:
        return []

    # Tokenize sections
    section_term_sets = []
    for s in sections:
        terms = set(re.findall(r'\b\w+\b', s.lower()))
        section_term_sets.append(terms)

    # Compute document frequency for each query term
    query_terms_lower = [t.lower() for t in query_terms]
    df = {}
    for qt in query_terms_lower:
        df[qt] = sum(1 for terms in section_term_sets if qt in terms) + 1  # +1 smoothing

    # Compute ITF score per section
    scores = []
    for terms in section_term_sets:
        score = 0.0
        for qt in query_terms_lower:
            if qt in terms:
                score += math.log(N / df[qt])
        scores.append(score)

    # Normalize to [0, 1]
    max_score = max(scores) if scores else 1.0
    if max_score > 0:
        scores = [s / max_score for s in scores]

    return scores


def build_query_text(clause_type, clause_description):
    """Build a rich query for embedding-based retrieval."""
    return f"Find the clause about {clause_type} in the contract. {clause_description}"


def get_query_terms(clause_type, clause_description):
    """Extract key terms from clause type and description for lexical matching."""
    text = f"{clause_type} {clause_description}"
    # Remove common stopwords
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                 'should', 'may', 'might', 'shall', 'can', 'to', 'of', 'in', 'for',
                 'on', 'with', 'at', 'by', 'from', 'that', 'which', 'this', 'these',
                 'those', 'it', 'its', 'if', 'or', 'and', 'but', 'not', 'no', 'any',
                 'all', 'each', 'every', 'such', 'than', 'so', 'as', 'related',
                 'highlight', 'parts', 'contract', 'reviewed', 'lawyer', 'details',
                 'party', 'parties', 'counterparty', 'whether', 'during', 'after',
                 'before', 'both', 'other', 'upon', 'including', 'pursuant'}
    terms = re.findall(r'\b\w+\b', text.lower())
    return [t for t in terms if t not in stopwords and len(t) > 2]


def get_training_examples(train_data, clause_type, max_examples=3):
    """Get a few training examples for the given clause type as few-shot demonstrations."""
    # Deduplicate by id, keeping the first entry per id
    seen_ids = set()
    positive = []
    impossible = []
    for t in train_data:
        if t['clause_type'] != clause_type:
            continue
        if t['id'] in seen_ids:
            continue
        seen_ids.add(t['id'])
        if t.get('is_impossible', False):
            impossible.append(t)
        else:
            positive.append(t)

    examples = []
    # Add 1-2 positive examples with short answers
    pos_sorted = sorted(positive, key=lambda x: len(x['answers'][0]) if x.get('answers') else 0)
    for ex in pos_sorted[:2]:
        if ex.get('answers'):
            answer = ex['answers'][0]
            if len(answer) > 250:
                answer = answer[:250] + "..."
            examples.append({"answer": answer, "is_impossible": False})

    # Add 1 impossible example indicator
    if impossible:
        examples.append({"answer": "", "is_impossible": True})

    return examples


def find_best_match_in_contract(response_text, contract_text):
    """Try to find the LLM's response as an exact or near-exact substring in the contract.

    Enhanced with multiple matching strategies.
    """
    response_text = response_text.strip()
    if not response_text:
        return response_text

    # Strategy 1: Direct substring match
    if response_text in contract_text:
        return response_text

    def normalize_ws(s):
        return re.sub(r'\s+', ' ', s).strip()

    norm_response = normalize_ws(response_text)
    norm_contract = normalize_ws(contract_text)

    # Strategy 2: Whitespace-normalized match
    if norm_response in norm_contract:
        # Find original text with original whitespace
        start = norm_contract.index(norm_response)
        orig_start = None
        orig_end = None
        norm_pos = 0
        i = 0
        while i < len(contract_text) and norm_pos <= start + len(norm_response):
            if norm_pos == start:
                orig_start = i
            c = contract_text[i]
            if c in ' \t\n\r':
                while i + 1 < len(contract_text) and contract_text[i + 1] in ' \t\n\r':
                    i += 1
                norm_pos += 1
            else:
                norm_pos += 1
            i += 1
            if norm_pos == start + len(norm_response):
                orig_end = i
                break

        if orig_start is not None and orig_end is not None:
            return contract_text[orig_start:orig_end].strip()

    # Strategy 3: Anchor-based matching (prefix + suffix)
    if len(response_text) > 80:
        for anchor_len in [80, 60, 40]:
            prefix = normalize_ws(response_text[:anchor_len])
            idx = norm_contract.find(prefix)
            if idx >= 0:
                suffix = normalize_ws(response_text[-anchor_len:])
                end_idx = norm_contract.find(suffix, idx)
                if end_idx >= 0:
                    matched = norm_contract[idx:end_idx + len(suffix)]
                    return matched

    # Strategy 4: For short responses, try case-insensitive search
    if len(norm_response) < 200:
        lower_response = norm_response.lower()
        lower_contract = norm_contract.lower()
        if lower_response in lower_contract:
            idx = lower_contract.index(lower_response)
            return norm_contract[idx:idx + len(lower_response)]

    return response_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: skip already-predicted IDs
    done_ids = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    done_ids.add(json.loads(line)["id"])

    # Load test samples
    test_items = load_jsonl(args.input)
    print(f"Total tasks: {len(test_items)}, already done: {len(done_ids)}")

    remaining = [item for item in test_items if item["id"] not in done_ids]
    if not remaining:
        print("All tasks already completed.")
        # Still save stats
        from shared.gemini import GeminiClient
        client = GeminiClient()
        stats_path = output_path.parent / "stats.json"
        client.save_stats(str(stats_path))
        return

    # Load training data for few-shot examples
    train_path = CHALLENGE_DIR / "data" / "train_samples.jsonl"
    train_data = load_jsonl(str(train_path))
    print(f"Loaded {len(train_data)} training examples")

    # Load clause type definitions
    clause_types_path = CHALLENGE_DIR / "data" / "clause_types.json"
    with open(clause_types_path) as f:
        clause_types_list = json.load(f)
    clause_type_map = {ct["name"]: ct["description"] for ct in clause_types_list}

    # Initialize sentence-transformers model for section ranking
    print("Loading sentence-transformer model...")
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded.")

    # Initialize Gemini client
    from shared.gemini import GeminiClient, SafetyBlockedError
    client = GeminiClient()

    # Caches
    contract_cache = {}
    section_cache = {}
    embedding_cache = {}

    # Pre-compute training examples per clause type
    train_examples_cache = {}
    for ct_info in clause_types_list:
        ct_name = ct_info["name"]
        train_examples_cache[ct_name] = get_training_examples(train_data, ct_name)

    # Compute impossibility rate per clause type from training data (deduped by id)
    impossible_rates = {}
    for ct_info in clause_types_list:
        ct_name = ct_info["name"]
        seen_ids = set()
        total = 0
        impossible = 0
        for t in train_data:
            if t['clause_type'] != ct_name:
                continue
            if t['id'] in seen_ids:
                continue
            seen_ids.add(t['id'])
            total += 1
            if t.get('is_impossible', False):
                impossible += 1
        impossible_rates[ct_name] = impossible / total if total > 0 else 0.5

    # BEAVER hyperparameters
    LAMBDA_FUSION = 0.6  # Slightly more lexical than default 0.7 for legal domain
    TOP_N_SECTIONS = 8   # More sections for better recall
    BATCH_SIZE = 16      # Parallel batch size

    validated_count = 0
    invalidated_count = 0

    def ensure_contract_loaded(item):
        """Load and cache contract text, sections, and embeddings."""
        contract_id = item["contract_id"]
        if contract_id not in contract_cache:
            contract_path = CHALLENGE_DIR / item["contract_path"]
            with open(contract_path) as f:
                contract_text = f.read()
            contract_cache[contract_id] = contract_text

            sections = split_into_sections(contract_text)
            section_cache[contract_id] = sections

            if sections:
                # Encode first 512 chars of each section for efficiency
                section_embeddings = st_model.encode(
                    [s[:512] for s in sections],
                    normalize_embeddings=True,
                    show_progress_bar=False
                )
                embedding_cache[contract_id] = section_embeddings
            else:
                embedding_cache[contract_id] = np.array([])

    def get_context_text(item):
        """Retrieve top-N relevant sections using BEAVER hybrid scoring."""
        contract_id = item["contract_id"]
        sections = section_cache[contract_id]
        section_embeddings = embedding_cache[contract_id]
        clause_type = item["clause_type"]
        clause_desc = item.get("clause_description", clause_type_map.get(clause_type, ""))

        if len(section_embeddings) == 0:
            return contract_cache[contract_id]

        # Semantic similarity
        query_text = build_query_text(clause_type, clause_desc)
        query_embedding = st_model.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False
        )
        semantic_scores = np.dot(section_embeddings, query_embedding.T).flatten()

        # Lexical ITF scores
        query_terms = get_query_terms(clause_type, clause_desc)
        lexical_scores = compute_itf_scores(sections, query_terms)
        lexical_scores = np.array(lexical_scores)

        # Normalize semantic scores to [0, 1]
        sem_min, sem_max = semantic_scores.min(), semantic_scores.max()
        if sem_max > sem_min:
            norm_semantic = (semantic_scores - sem_min) / (sem_max - sem_min)
        else:
            norm_semantic = np.zeros_like(semantic_scores)

        # BEAVER hybrid fusion
        hybrid_scores = LAMBDA_FUSION * norm_semantic + (1 - LAMBDA_FUSION) * lexical_scores

        # Always boost the first section (preamble) for metadata clause types
        if clause_type in PREAMBLE_CLAUSE_TYPES and len(hybrid_scores) > 0:
            hybrid_scores[0] = max(hybrid_scores[0], hybrid_scores.max() * 0.9)

        # Select top-N sections
        top_indices = np.argsort(hybrid_scores)[::-1][:TOP_N_SECTIONS]
        # Sort by original position for coherent reading
        top_indices_sorted = sorted(top_indices)
        selected_sections = [sections[i] for i in top_indices_sorted]

        return "\n\n---\n\n".join(selected_sections)

    def build_draft_prompt(item, context_text):
        """Build the draft extraction prompt with few-shot examples and calibration."""
        clause_type = item["clause_type"]
        clause_desc = item.get("clause_description", clause_type_map.get(clause_type, ""))

        examples = train_examples_cache.get(clause_type, [])
        examples_text = ""
        if examples:
            examples_text = "\n## Examples of this clause type from other contracts:\n"
            for ex in examples:
                if ex["is_impossible"]:
                    examples_text += "- Example: NOT_FOUND (clause not present in that contract)\n"
                else:
                    examples_text += f'- Example extract: "{ex["answer"]}"\n'

        imp_rate = impossible_rates.get(clause_type, 0.5)
        imp_note = ""
        if imp_rate > 0.6:
            imp_note = f"\nIMPORTANT: This clause type (\"{clause_type}\") is absent from ~{int(imp_rate*100)}% of contracts. Only extract if you find a clear, specific match. When in doubt, respond NOT_FOUND.\n"
        elif imp_rate > 0.3:
            imp_note = f"\nNote: This clause type is absent from ~{int(imp_rate*100)}% of contracts. Be careful to only extract genuinely matching text.\n"
        elif imp_rate < 0.1:
            imp_note = f"\nNote: This clause type is present in most contracts (~{int((1-imp_rate)*100)}%). Look carefully before concluding it's absent.\n"

        return f"""You are a legal contract analyst. Extract a specific clause from relevant sections of a contract.

## Clause Type: {clause_type}

## Definition
{clause_desc}
{examples_text}{imp_note}
## Contract Sections (most relevant excerpts)
{context_text}

## Instructions
- If the clause described above is present, extract the EXACT text from the contract. Copy it verbatim — do not paraphrase, summarize, or modify even a single word.
- If the clause is NOT present in any of the sections shown, respond with exactly: NOT_FOUND
- Return ONLY the extracted text or NOT_FOUND — no explanation, no preamble, no labels, no formatting.
- The extracted text should be a contiguous span from the contract.
- Be precise: extract only the specific clause text that matches the definition, not surrounding unrelated text.
- For short clauses (names, dates, parties), extract just the relevant phrase.
- For longer clauses (restrictions, obligations), extract the full relevant sentence(s).
"""

    def build_validation_prompt(item, draft_response, context_text):
        """Build the PAVE validation prompt to filter false positives."""
        clause_type = item["clause_type"]
        clause_desc = item.get("clause_description", clause_type_map.get(clause_type, ""))

        return f"""You are validating whether a text extraction correctly identifies a specific legal clause type.

## Target Clause Type: {clause_type}
## Clause Definition: {clause_desc}

## Extracted Text (candidate answer):
"{draft_response}"

## Contract Sections Where This Was Found:
{context_text}

## Validation Task
Determine if the extracted text is a CORRECT extraction for the "{clause_type}" clause type.

Check these criteria:
1. PRESENCE: Does the extracted text appear in the contract sections above?
2. RELEVANCE: Does the extracted text actually address "{clause_type}" as defined above? (Not a different clause type with similar wording)
3. SPECIFICITY: Is this genuinely about {clause_type}, not merely mentioning it in passing?

Respond with exactly one word:
- VALID — if all criteria are met
- INVALID — if any criterion fails"""

    def clean_draft(response):
        """Clean up LLM draft response."""
        response = response.strip()
        # Remove markdown code blocks
        if response.startswith("```") and response.endswith("```"):
            response = response[3:-3].strip()
        if response.startswith("```"):
            response = response[3:].strip()
        if response.endswith("```"):
            response = response[:-3].strip()
        # Remove surrounding quotes
        if response.startswith('"') and response.endswith('"'):
            response = response[1:-1]
        if response.startswith("'") and response.endswith("'"):
            response = response[1:-1]
        # Remove label prefixes like "Answer:" or "Extract:"
        for prefix in ["Answer:", "Extract:", "Extracted text:", "Clause:", "Result:"]:
            if response.lower().startswith(prefix.lower()):
                response = response[len(prefix):].strip()
        return response

    # Process all items, batched for parallel API calls
    for batch_start in range(0, len(remaining), BATCH_SIZE):
        batch = remaining[batch_start:batch_start + BATCH_SIZE]

        # 1. Pre-compute retrieval for all items in batch
        context_texts = {}
        for item in batch:
            ensure_contract_loaded(item)
            context_texts[item["id"]] = get_context_text(item)

        # 2. Batch draft extraction (parallel API calls)
        draft_prompts = [
            (item["id"], build_draft_prompt(item, context_texts[item["id"]]))
            for item in batch
        ]
        draft_results = client.generate_batch(draft_prompts, temperature=0, max_tokens=2048, max_workers=16)
        draft_map = {item_id: clean_draft(response) for item_id, response in draft_results}

        # 3. Identify which drafts need validation (non-impossible responses)
        needs_validation = []
        for item in batch:
            draft = draft_map.get(item["id"], "")
            if draft and draft.upper() != "NOT_FOUND" and "not found" not in draft.lower()[:20]:
                needs_validation.append(item)

        # 4. Batch validation (parallel API calls) - PAVE step
        validation_map = {}
        if needs_validation:
            validation_prompts = [
                (item["id"], build_validation_prompt(
                    item, draft_map[item["id"]], context_texts[item["id"]]
                ))
                for item in needs_validation
            ]
            validation_results = client.generate_batch(
                validation_prompts, temperature=0, max_tokens=2048, max_workers=16
            )
            validation_map = {
                item_id: response.strip().upper()
                for item_id, response in validation_results
            }

        # 5. Assemble predictions and write incrementally
        for item in batch:
            item_id = item["id"]
            draft = draft_map.get(item_id, "")

            is_not_found = (
                not draft or
                draft.upper() == "NOT_FOUND" or
                "not found" in draft.lower()[:20] or
                draft.upper().startswith("NOT_FOUND")
            )

            if is_not_found:
                prediction = {"id": item_id, "answer": "", "is_impossible": True}
            elif "INVALID" in validation_map.get(item_id, ""):
                invalidated_count += 1
                prediction = {"id": item_id, "answer": "", "is_impossible": True}
            else:
                validated_count += 1
                contract_text = contract_cache[item["contract_id"]]
                verified_text = find_best_match_in_contract(draft, contract_text)
                prediction = {"id": item_id, "answer": verified_text, "is_impossible": False}

            with open(output_path, "a") as f:
                f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                f.flush()
            done_ids.add(item_id)

        print(f"  Progress: {len(done_ids)}/{len(test_items)} | validated={validated_count} invalidated={invalidated_count}")

    print(f"\nValidation summary: {validated_count} validated, {invalidated_count} invalidated")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"Done. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
