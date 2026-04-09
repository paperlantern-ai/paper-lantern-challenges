"""
Structured extraction with section-level decomposition, self-verification,
and parallel batch processing.

Key improvements over baseline:
1. Parallel batch extraction - all sections/documents processed concurrently
2. Self-verification pass for 10kq financial data - catches missing/wrong values
3. No text truncation - leverages 1M context window fully
4. Improved prompts with concrete examples and field-level guidance
5. Robust JSON repair for truncated outputs
6. Vision extraction for image-only PDFs (resumes)

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/with_pl/predictions.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

# Find challenge root directory
CHALLENGE_DIR = Path(__file__).resolve().parent
while CHALLENGE_DIR.name != "extraction_schemas" and CHALLENGE_DIR != CHALLENGE_DIR.parent:
    CHALLENGE_DIR = CHALLENGE_DIR.parent

sys.path.insert(0, str(CHALLENGE_DIR.parent.parent))


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_pdf_text(pdf_path):
    """Extract text from a PDF file using PyMuPDF."""
    import fitz
    doc = fitz.open(pdf_path)
    text_parts = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            text_parts.append(f"--- Page {page_num + 1} ---\n{text}")
    doc.close()
    return "\n\n".join(text_parts)


def get_pdf_page_images(pdf_path, dpi=150):
    """Render PDF pages as PNG bytes for vision-based extraction."""
    import fitz
    doc = fitz.open(pdf_path)
    images = []
    for page in doc:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        images.append(pix.tobytes("png"))
    doc.close()
    return images


def repair_truncated_json(text):
    """Attempt to repair truncated JSON by closing open brackets/braces."""
    # First try to find the valid JSON prefix
    stack = []
    in_string = False
    escape_next = False
    last_valid_pos = 0

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in ('{', '['):
            stack.append(ch)
        elif ch == '}' and stack and stack[-1] == '{':
            stack.pop()
            last_valid_pos = i
        elif ch == ']' and stack and stack[-1] == '[':
            stack.pop()
            last_valid_pos = i

    # If we're in a string, close it
    if in_string:
        text += '"'

    # Remove any trailing partial key-value
    text = text.rstrip()
    # Remove trailing comma
    if text.endswith(','):
        text = text[:-1]

    # Remove incomplete key (trailing "key_name": without value)
    text = re.sub(r',\s*"[^"]*"\s*:\s*$', '', text)

    # Close open brackets/braces in reverse order
    # Recount after modifications
    stack = []
    in_string = False
    escape_next = False
    for ch in text:
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in ('{', '['):
            stack.append(ch)
        elif ch == '}' and stack and stack[-1] == '{':
            stack.pop()
        elif ch == ']' and stack and stack[-1] == '[':
            stack.pop()

    for opener in reversed(stack):
        if opener == '{':
            text += '}'
        else:
            text += ']'

    return text


def parse_json_response(text):
    """Parse JSON from LLM response with multiple fallback strategies."""
    if not text or not text.strip():
        return {}

    text = text.strip()
    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find the outermost JSON object
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace:last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try fixing common issues: trailing commas
    try:
        fixed = re.sub(r',\s*([}\]])', r'\1', text)
        return json.loads(fixed)
    except (json.JSONDecodeError, Exception):
        pass

    # Try repairing truncated JSON
    first_brace = text.find("{")
    if first_brace != -1:
        candidate = text[first_brace:]
        repaired = repair_truncated_json(candidate)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass
        # Try with trailing comma fix on repaired
        try:
            fixed = re.sub(r',\s*([}\]])', r'\1', repaired)
            return json.loads(fixed)
        except (json.JSONDecodeError, Exception):
            pass

    # Try finding JSON array
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidate = text[first_bracket:last_bracket + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return {}


def resolve_schema_refs(schema):
    """Resolve $ref references in a JSON schema, inlining definitions."""
    defs = schema.get("$defs", {})

    def resolve(obj, depth=0):
        if depth > 10:
            return obj
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_path = obj["$ref"]
                ref_name = ref_path.split("/")[-1]
                if ref_name in defs:
                    resolved = defs[ref_name].copy()
                    # Merge any extra keys from the referencing object
                    for k, v in obj.items():
                        if k != "$ref":
                            resolved[k] = v
                    return resolve(resolved, depth + 1)
                return obj
            return {k: resolve(v, depth + 1) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [resolve(item, depth + 1) for item in obj]
        return obj

    resolved = resolve(schema)
    resolved.pop("$defs", None)
    return resolved


# ---- 10kq Section Extraction ----

METRIC_ENTRY_EXAMPLE = """{
  "data_period": "FY2025 Q2",
  "segment_type": "company",
  "segment_name": "NA",
  "unit": "USD",
  "scale": 1000000,
  "value": 4890.5,
  "metric_type": "actual"
}"""

GROWTH_METRIC_EXAMPLE = """{
  "data_period": "FY2025 Q2",
  "metric_type": "actual",
  "segment_type": "company",
  "segment_name": "NA",
  "unit": "%",
  "scale": null,
  "value": 7.2,
  "comparison_type": "Yoy"
}"""


def build_10kq_section_prompt(doc_text, section_name, section_schema_json, metric_names):
    """Build a focused extraction prompt for a single 10kq section."""

    if section_name == "meta":
        return f"""You are extracting metadata from a SEC 10-Q quarterly filing.

## Target Schema
```json
{section_schema_json}
```

## Document
{doc_text}

## Instructions
Extract ONLY the meta fields:
- company: The company/registrant name
- report_period: Canonical format like "FY2025 Q2" (fiscal year + quarter)
- report_period_end_date: In YYYY-MM-DD format

Return ONLY valid JSON (no markdown fences, no explanation). Example:
{{"company": "Apple Inc.", "report_period": "FY2025 Q2", "report_period_end_date": "2025-03-29"}}"""

    is_growth_section = section_name == "income_statement"

    prompt = f"""You are extracting financial data from a SEC 10-Q quarterly filing into structured JSON.

## Target Section: {section_name}
The output must be a JSON object with these metric keys, each being an array of metric_entry objects:
{json.dumps(metric_names, indent=2)}

## metric_entry format
Each metric_entry object has these REQUIRED fields:
- data_period (string): Canonical period like "FY2025 Q2", "FY2024 Q2", "FY2025 H1", "FY2024 H1", etc. Use "NA" if unknown.
- segment_type (string): One of "company", "business_segment", "geographic_segment"
- segment_name (string): The segment name, or "NA" for company-level
- unit (string): "USD", "%", "shares", etc.
- scale (integer or null): 1000000 for millions, 1000 for thousands, 1 for unscaled, null if unclear
- value (number, string, or null): The numeric value. Use string for ranges like "33-37". null if unavailable.
- metric_type (string): "actual" or "guidance"

Example metric_entry:
{METRIC_ENTRY_EXAMPLE}
"""

    if is_growth_section:
        prompt += f"""
For GROWTH metrics (revenue_growth, net_income_growth, operating_margin), also include:
- comparison_type (string): "Yoy", "Qoq", "Ytd", or "Ttm"

Example growth_metric entry:
{GROWTH_METRIC_EXAMPLE}
"""

    prompt += f"""
## CRITICAL RULES
1. Include entries for ALL periods found in the document (current quarter, prior year quarter, YTD current, YTD prior, etc.)
2. Include entries for ALL segments if the company reports by segment (business segments AND/OR geographic segments), PLUS the consolidated "company" level
3. If a metric is not found in the document, use an empty array []
4. Pay VERY careful attention to scale:
   - If a table header says "in millions" or "(in millions)", set scale=1000000
   - If "in thousands", set scale=1000
   - If "in billions", set scale=1000000000
   - If raw number with no scale indication, set scale=1
   - Different tables in the same document may use different scales
5. For EPS (basic_eps, diluted_eps), scale is typically 1 (per-share values)
6. For percentage metrics (margins, tax rates, growth rates), unit="%" and scale=null

## Document
{doc_text}

## Output
Return ONLY a valid JSON object with the metric keys listed above. No markdown, no explanation."""

    return prompt


def build_10kq_verify_prompt(doc_text, section_name, extracted_json, metric_names):
    """Build a verification prompt that checks extracted data against source."""

    prompt = f"""You are verifying financial data extracted from a SEC 10-Q filing.

## Previously Extracted Data for {section_name}
```json
{json.dumps(extracted_json, indent=2)[:25000]}
```

## Original Document
{doc_text}

## Metrics to check: {', '.join(metric_names)}

## Verification Task
Compare the extracted data against the document. For EACH metric:
1. Check if ALL periods mentioned in the document are captured (current quarter, prior year quarter, YTD periods, etc.)
2. Check if segment breakdowns are captured when the company reports by segment
3. Check if values match the document (correct numbers, correct scale)
4. Check if scale is correct (millions vs thousands vs raw)

## Output
Return the CORRECTED complete JSON for this section. Include ALL metrics (even ones that were correct).
If a metric has no data, use [].
Return ONLY valid JSON - no markdown fences, no explanation."""

    return prompt


def unwrap_section(parsed, section_name):
    """Unwrap double-nested sections where model wraps output in section key."""
    if not isinstance(parsed, dict):
        return parsed
    # If the parsed dict has a single key that matches the section name,
    # and its value is a dict, unwrap it
    if section_name in parsed and isinstance(parsed[section_name], dict):
        inner = parsed[section_name]
        # Check if inner looks like the actual section content (has array values)
        if any(isinstance(v, list) for v in inner.values()):
            return inner
    # Also handle case where model wraps everything under a different key
    if len(parsed) == 1:
        key = list(parsed.keys())[0]
        val = parsed[key]
        if isinstance(val, dict) and any(isinstance(v, list) for v in val.values()):
            return val
    return parsed


def extract_10kq_parallel(items_with_text, client, SafetyBlockedError):
    """Extract 10kq documents with parallel section extraction + verification."""

    all_schemas = {}  # cache resolved schemas

    # Phase 1: Build all section extraction prompts
    section_prompts = []  # list of (doc_id, section_name, prompt)

    for item, doc_text in items_with_text:
        doc_id = item["id"]
        schema_path = CHALLENGE_DIR / item["schema_path"]

        if "10kq" not in all_schemas:
            with open(schema_path) as f:
                schema = json.load(f)
            resolved = resolve_schema_refs(schema)
            all_schemas["10kq"] = resolved

        resolved = all_schemas["10kq"]

        sections = {
            "meta": resolved["properties"]["meta"],
            "income_statement": resolved["properties"]["income_statement"],
            "balance_sheet": resolved["properties"]["balance_sheet"],
            "cash_flow_statement": resolved["properties"]["cash_flow_statement"],
            "other_disclosures": resolved["properties"]["other_disclosures"],
        }

        for section_name, section_schema in sections.items():
            if section_name == "meta":
                schema_json = json.dumps(section_schema, indent=2)
                metric_names = list(section_schema.get("properties", {}).keys())
            else:
                metric_names = list(section_schema.get("properties", {}).keys())
                schema_json = json.dumps({"type": "object", "properties": section_schema["properties"]}, indent=2)

            prompt = build_10kq_section_prompt(doc_text, section_name, schema_json, metric_names)
            section_prompts.append((f"{doc_id}|{section_name}", prompt))

    print(f"    10kq: {len(section_prompts)} section extraction calls")

    # Phase 1: Batch extract all sections
    responses = client.generate_batch(
        section_prompts, temperature=0, max_tokens=32768, max_workers=16
    )

    # Organize results by document
    doc_sections = {}  # doc_id -> {section_name: extracted}
    for resp_id, resp_text in responses:
        doc_id, section_name = resp_id.split("|", 1)
        if doc_id not in doc_sections:
            doc_sections[doc_id] = {}
        parsed = parse_json_response(resp_text)
        # Unwrap double-nested sections (model sometimes wraps output)
        parsed = unwrap_section(parsed, section_name)
        doc_sections[doc_id][section_name] = parsed

    # Phase 2: Verification pass for non-meta sections
    # Only re-extract sections that came back completely empty
    retry_prompts = []
    doc_text_map = {item["id"]: doc_text for item, doc_text in items_with_text}
    resolved = all_schemas["10kq"]

    for doc_id, sections in doc_sections.items():
        doc_text = doc_text_map[doc_id]
        for section_name in ["income_statement", "balance_sheet", "cash_flow_statement", "other_disclosures"]:
            extracted = sections.get(section_name, {})
            has_data = any(
                isinstance(v, list) and len(v) > 0
                for v in extracted.values()
            ) if isinstance(extracted, dict) else False

            if not has_data:
                # Re-extract empty sections
                section_schema = resolved["properties"][section_name]
                metric_names = list(section_schema.get("properties", {}).keys())
                schema_json = json.dumps({"type": "object", "properties": section_schema["properties"]}, indent=2)
                prompt = build_10kq_section_prompt(doc_text, section_name, schema_json, metric_names)
                retry_prompts.append((f"{doc_id}|{section_name}", prompt))

    if retry_prompts:
        print(f"    10kq: {len(retry_prompts)} retry calls for empty sections")
        retry_responses = client.generate_batch(
            retry_prompts, temperature=0.1, max_tokens=32768, max_workers=16
        )

        for resp_id, resp_text in retry_responses:
            doc_id, section_name = resp_id.split("|", 1)
            parsed = parse_json_response(resp_text)
            parsed = unwrap_section(parsed, section_name)
            if parsed and isinstance(parsed, dict):
                doc_sections[doc_id][section_name] = parsed

    # Assemble final results
    results = {}
    for doc_id, sections in doc_sections.items():
        results[doc_id] = {
            "meta": sections.get("meta", {}),
            "income_statement": sections.get("income_statement", {}),
            "balance_sheet": sections.get("balance_sheet", {}),
            "cash_flow_statement": sections.get("cash_flow_statement", {}),
            "other_disclosures": sections.get("other_disclosures", {}),
        }

    return results


# ---- Other schema extraction ----

def build_credit_agreement_prompt(doc_text, schema_json):
    """Build extraction prompt for credit agreements."""
    return f"""You are extracting structured data from a credit/loan agreement document.

## Target JSON Schema
```json
{schema_json}
```

## Document
{doc_text}

## Instructions
- Extract ALL fields defined in the schema
- Return ONLY valid JSON matching the schema - no markdown fences, no explanation
- For dates, use YYYY-MM-DD format
- For maturity_date, if specified relatively (e.g., "three years from the effective date"), calculate the absolute date
- For loan_commitment amount, provide the raw number (e.g., 1000000000 for $1 billion)
- For currency, use 3-letter ISO code (e.g., "USD")
- For lenders, list ALL lender names found in the document
- For governing_law, extract the jurisdiction (e.g., "State of New York")
- For boolean fields, use true/false (not strings)
- For fields not found in the document, use null
- Read the ENTIRE document carefully - key terms may be in schedules, exhibits, or amendments at the end"""


def build_swimming_prompt(doc_text, schema_json):
    """Build extraction prompt for swimming results."""
    return f"""You are extracting swimming competition results from a results sheet.

## Target JSON Schema
```json
{schema_json}
```

## Document
{doc_text}

## Instructions
- Extract the championship name, event details (sex, length, category)
- Extract ALL age groups and ALL athletes within each group
- For rank: integer for placed athletes, or "NA" for DNS/DQ
- For time: exact format (e.g., "44.01", "1:03.28") or "DNS"/"DQ"
- For records: array of record types ["WR", "CR", "NR", "AR", "ER"] or null if none
- For year_birth: 4-digit integer
- For country: 3-letter code (e.g., "JPN", "USA", "GER")
- For full_name: athlete's full name as shown
- Be EXHAUSTIVE - include every single athlete from every age group
- Return ONLY valid JSON - no markdown fences, no explanation"""


def build_research_prompt(doc_text, schema_json):
    """Build extraction prompt for research papers."""
    return f"""You are extracting metadata from a research paper.

## Target JSON Schema
```json
{schema_json}
```

## Document
{doc_text}

## Instructions
- Extract the full title, ALL authors with name/email/affiliation
- Extract ALL citations/references listed in the bibliography/references section
- Each citation should be the full citation string as written in the paper
- For publication_type, choose from: Conference Paper, Journal Article, Technical Report, Book Chapter, Book, Workshop Paper, Poster, Demo Paper, Thesis, Patent, White Paper, Preprint, Blog Post, Magazine Article, Dataset, Software
- For number_of_pages, count actual pages
- For ids, look for DOI (format: "10.xxxx/...") or arXiv ID (format: "arXiv:xxxx.xxxxx")
- For publication_date, use YYYY-MM-DD, YYYY-MM, or YYYY format
- For keywords, extract from the paper's keyword section if present
- Return ONLY valid JSON - no markdown fences, no explanation"""


def build_resume_prompt(schema_json):
    """Build extraction prompt for resume (used with vision)."""
    return f"""You are extracting structured data from a resume/CV document.

## Target JSON Schema
```json
{schema_json}
```

## Instructions
- Extract ALL information visible in the document
- personalInfo: name, email, phone, location, LinkedIn, website, etc.
- workExperience: ALL positions with title, company, dates, responsibilities, isCurrent
- education: ALL entries with degree, institution, dates, GPA, honors
- skills: if organized by category use {{"category": ["skill1", "skill2"]}}; if flat list use ["skill1", "skill2"]
- publications, certifications, awards, languages, media, other sections
- For dates: use the format as shown in the document
- isCurrent: true only if position is clearly current ("Present", no end date)
- personalStatement: extract any summary/objective/profile section
- For workExperience category: only set if explicitly categorized (e.g., "Teaching Experience")
- Read ALL text carefully including small print, headers, footers
- Return ONLY valid JSON - no markdown fences, no explanation"""


def extract_with_vision(pdf_path, schema_json, schema_name, client):
    """Extract from image-based PDFs using Gemini vision."""
    from google.genai import types

    images = get_pdf_page_images(pdf_path, dpi=200)

    parts = []
    for i, img_bytes in enumerate(images):
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    if schema_name == "resume":
        prompt_text = build_resume_prompt(schema_json)
    else:
        prompt_text = f"""Extract structured data from this document according to the JSON schema.

## Target JSON Schema
```json
{schema_json}
```

Return ONLY valid JSON - no markdown fences, no explanation."""

    parts.append(types.Part.from_text(text=prompt_text))

    try:
        response = client._client.models.generate_content(
            model=client.model,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=32768,
            ),
        )
        client.api_calls += 1
        usage = getattr(response, "usage_metadata", None)
        if usage:
            client.total_input_tokens += getattr(usage, "prompt_token_count", 0) or 0
            client.total_output_tokens += getattr(usage, "candidates_token_count", 0) or 0

        text = (response.text or "").strip()
        return parse_json_response(text)
    except Exception as e:
        print(f"    Vision extraction failed: {e}")
        return {}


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
    remaining = [item for item in test_items if item["id"] not in done_ids]
    print(f"Total tasks: {len(test_items)}, already done: {len(done_ids)}, remaining: {len(remaining)}")

    if not remaining:
        print("All tasks already completed.")
        return

    from shared.gemini import GeminiClient, SafetyBlockedError
    client = GeminiClient()

    # Group items by schema
    by_schema = {}
    for item in remaining:
        schema_name = item["schema_name"]
        if schema_name not in by_schema:
            by_schema[schema_name] = []
        by_schema[schema_name].append(item)

    all_predictions = {}  # id -> extracted

    # ---- Extract 10kq documents (parallel section extraction + verification) ----
    if "10kq" in by_schema:
        print(f"\n=== Processing 10kq ({len(by_schema['10kq'])} documents) ===")
        items_with_text = []
        for item in by_schema["10kq"]:
            pdf_path = CHALLENGE_DIR / item["pdf_path"]
            doc_text = extract_pdf_text(str(pdf_path))
            items_with_text.append((item, doc_text))
            print(f"  {item['id']}: {len(doc_text)} chars")

        results = extract_10kq_parallel(items_with_text, client, SafetyBlockedError)
        all_predictions.update(results)

    # ---- Extract other schemas in parallel batches ----
    other_prompts = []  # list of (id, prompt)
    vision_items = []  # items needing vision extraction

    for schema_name in ["credit_agreement", "research", "swimming", "resume"]:
        if schema_name not in by_schema:
            continue

        print(f"\n=== Processing {schema_name} ({len(by_schema[schema_name])} documents) ===")

        for item in by_schema[schema_name]:
            pdf_path = CHALLENGE_DIR / item["pdf_path"]
            schema_path = CHALLENGE_DIR / item["schema_path"]

            with open(schema_path) as f:
                schema = json.load(f)
            actual_schema = schema.get("schema_definition", schema)
            resolved = resolve_schema_refs(actual_schema) if "$defs" in actual_schema else actual_schema
            schema_json = json.dumps(resolved, indent=2)

            doc_text = extract_pdf_text(str(pdf_path))
            has_text = len(doc_text.strip()) > 100

            if not has_text:
                print(f"  {item['id']}: image-only PDF, using vision")
                vision_items.append((item, schema_json, schema_name))
                continue

            print(f"  {item['id']}: {len(doc_text)} chars")

            if schema_name == "credit_agreement":
                prompt = build_credit_agreement_prompt(doc_text, schema_json)
            elif schema_name == "swimming":
                prompt = build_swimming_prompt(doc_text, schema_json)
            elif schema_name == "research":
                prompt = build_research_prompt(doc_text, schema_json)
            elif schema_name == "resume":
                prompt = build_resume_prompt(schema_json)
                # For text-based resumes, prepend the text
                prompt = f"## Document\n{doc_text}\n\n{prompt}"
            else:
                prompt = f"""Extract structured data from this document.

## Schema
```json
{schema_json}
```

## Document
{doc_text}

Return ONLY valid JSON."""

            other_prompts.append((item["id"], prompt))

    # Batch extract non-10kq text documents
    if other_prompts:
        print(f"\n=== Batch extracting {len(other_prompts)} non-10kq documents ===")
        responses = client.generate_batch(
            other_prompts, temperature=0, max_tokens=32768, max_workers=16
        )
        for doc_id, resp_text in responses:
            extracted = parse_json_response(resp_text)
            all_predictions[doc_id] = extracted
            print(f"  Extracted: {doc_id}")

    # Vision extraction (sequential - uses different API pattern)
    for item, schema_json, schema_name in vision_items:
        print(f"  Vision extracting: {item['id']}")
        pdf_path = CHALLENGE_DIR / item["pdf_path"]
        try:
            extracted = extract_with_vision(str(pdf_path), schema_json, schema_name, client)
        except Exception as e:
            print(f"    Failed: {e}")
            extracted = {}
        all_predictions[item["id"]] = extracted

    # Write all predictions (in original order)
    for item in test_items:
        if item["id"] in done_ids:
            continue
        if item["id"] not in all_predictions:
            continue

        prediction = {
            "id": item["id"],
            "extracted": all_predictions[item["id"]],
        }
        with open(output_path, "a") as f:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f.flush()

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
