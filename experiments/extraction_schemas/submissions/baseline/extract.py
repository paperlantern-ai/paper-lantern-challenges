"""
Structured extraction with schema decomposition and multi-pass strategies.

Key strategies:
1. Schema decomposition: split complex schemas (10kq) into sections, extract separately
2. Vision-based extraction for image PDFs (resumes with no extractable text)
3. Smart text chunking for very long documents
4. Robust JSON parsing with multiple fallback strategies
5. Higher max_tokens for data-heavy extractions

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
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
    for page in doc:
        text_parts.append(page.get_text())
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
    # Track open brackets and braces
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

    # If we're in a string, close it
    if in_string:
        text += '"'

    # Remove any trailing comma
    text = text.rstrip()
    if text.endswith(','):
        text = text[:-1]

    # Close open brackets/braces in reverse order
    for opener in reversed(stack):
        if opener == '{':
            text += '}'
        else:
            text += ']'

    return text


def parse_json_response(text):
    """Parse JSON from LLM response with multiple fallback strategies."""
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
    # Find first { and last }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1:
        candidate = text[first_brace:last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try to find JSON array
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1:
        candidate = text[first_bracket:last_bracket + 1]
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

    # Try repairing truncated JSON (output cut off by max_tokens)
    first_brace = text.find("{")
    if first_brace != -1:
        candidate = text[first_brace:]
        repaired = repair_truncated_json(candidate)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass
        # Also try with trailing comma fix
        try:
            fixed = re.sub(r',\s*([}\]])', r'\1', repaired)
            return json.loads(fixed)
        except (json.JSONDecodeError, Exception):
            pass

    return {}


def truncate_text(text, max_chars=100000):
    """Truncate text to max_chars, keeping beginning and end."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n\n[... middle section omitted for length ...]\n\n" + text[-half:]


def resolve_schema_refs(schema):
    """Resolve $ref references in a JSON schema, inlining definitions."""
    defs = schema.get("$defs", {})

    def resolve(obj):
        if isinstance(obj, dict):
            if "$ref" in obj:
                ref_path = obj["$ref"]  # e.g., "#/$defs/metric_entry"
                ref_name = ref_path.split("/")[-1]
                if ref_name in defs:
                    return resolve(defs[ref_name].copy())
                return obj
            return {k: resolve(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [resolve(item) for item in obj]
        return obj

    resolved = resolve(schema)
    resolved.pop("$defs", None)
    return resolved


def build_extraction_prompt(doc_text, schema_json, schema_name, section_hint=None):
    """Build an extraction prompt with schema-specific guidance."""
    prompt = f"""Extract structured data from the following document according to the JSON schema below.

## JSON Schema
```json
{schema_json}
```

## Document Text
{doc_text}

## Instructions
- Extract ALL fields defined in the schema from the document
- Return ONLY valid JSON matching the schema — no explanation, no markdown code fences
- For fields not found in the document, use null
- For array fields, include ALL matching items found in the document
- Be precise: copy exact values from the document (names, numbers, dates)
- For nested objects, include all sub-fields
"""

    if schema_name == "10kq":
        prompt += """
## Financial Data Guidelines
- Each metric is an array of metric_entry objects
- metric_entry has: data_period (e.g. "FY2025 Q2"), segment_type ("company"/"business_segment"/"geographic_segment"), segment_name ("NA" for company-level), unit (e.g. "USD", "%"), scale (e.g. 1000000 for millions, 1000 for thousands, 1 for unscaled, null if unclear), value (number or null), metric_type ("actual" or "guidance")
- Include entries for ALL periods mentioned (current quarter, prior year quarter, YTD, etc.)
- For growth metrics, also include comparison_type ("Yoy"/"Qoq"/"Ytd"/"Ttm")
- Use empty arrays [] for metrics not found in the document
- Pay careful attention to the scale: if numbers are "in millions", scale=1000000
"""
        if section_hint:
            prompt += f"\n## Focus\nExtract ONLY the {section_hint} section fields.\n"

    elif schema_name == "credit_agreement":
        prompt += """
## Credit Agreement Guidelines
- For dates, use YYYY-MM-DD format
- For maturity_date, calculate the absolute date if specified relatively
- For loan_commitment amount, provide the raw number (e.g. 1000000000 for $1 billion)
- For currency, use 3-letter ISO code (e.g. "USD")
- For lenders, list ALL lender names found in the document
- For governing_law, extract the jurisdiction (e.g. "State of New York")
"""

    elif schema_name == "swimming":
        prompt += """
## Swimming Results Guidelines
- Extract ALL age groups and ALL athletes within each age group
- rank should be an integer for placed athletes, or "NA" for DNS/DQ
- time should be exact (e.g. "44.01", "1:03.28") or "DNS"/"DQ"
- records should be an array of record types ["WR", "CR", etc.] or null
- year_birth should be a 4-digit integer
- country should be a 3-letter code (e.g. "JPN", "USA")
"""

    elif schema_name == "resume":
        prompt += """
## Resume Guidelines
- Extract ALL work experience entries, education entries, publications, certifications
- For skills: if organized by category in the document, use object format {"category": ["skill1", "skill2"]}; if flat list, use array format
- For dates: use the format as shown in the document
- isCurrent should be true only if the position is clearly current (e.g. "Present", no end date)
- personalStatement: extract any summary/objective/profile section
- For workExperience category: only set if work is explicitly categorized (e.g. "Teaching Experience", "Research Experience")
"""

    elif schema_name == "research":
        prompt += """
## Research Paper Guidelines
- Extract ALL authors with name, email (if available), and affiliation
- Extract ALL citations/references listed in the paper
- For publication_type, choose from: Conference Paper, Journal Article, Technical Report, Book Chapter, Book, Workshop Paper, Poster, Demo Paper, Thesis, Patent, White Paper, Preprint, Blog Post, Magazine Article, Dataset, Software
- For number_of_pages, count the actual pages in the document
- For ids, look for DOI, arXiv ID, etc.
"""

    return prompt


def extract_10kq_by_section(doc_text, schema, client, SafetyBlockedError):
    """Extract 10kq data section by section for better accuracy."""
    resolved = resolve_schema_refs(schema)

    sections = {
        "meta": {
            "type": "object",
            "properties": resolved["properties"]["meta"]["properties"],
        },
        "income_statement": {
            "type": "object",
            "properties": resolved["properties"]["income_statement"]["properties"],
        },
        "balance_sheet": {
            "type": "object",
            "properties": resolved["properties"]["balance_sheet"]["properties"],
        },
        "cash_flow_statement": {
            "type": "object",
            "properties": resolved["properties"]["cash_flow_statement"]["properties"],
        },
        "other_disclosures": {
            "type": "object",
            "properties": resolved["properties"]["other_disclosures"]["properties"],
        },
    }

    result = {}
    doc_text_truncated = truncate_text(doc_text, max_chars=120000)

    for section_name, section_schema in sections.items():
        print(f"    Extracting {section_name}...")
        prompt = build_extraction_prompt(
            doc_text_truncated,
            json.dumps(section_schema, indent=2),
            "10kq",
            section_hint=section_name,
        )

        try:
            response = client.generate(prompt, temperature=0, max_tokens=32768)
            parsed = parse_json_response(response)
            result[section_name] = parsed
        except SafetyBlockedError:
            print(f"    Safety blocked for section {section_name}")
            result[section_name] = {}

    return result


def extract_with_vision(pdf_path, schema_json, schema_name, client):
    """Extract from image-based PDFs using Gemini vision."""
    from google.genai import types

    images = get_pdf_page_images(pdf_path, dpi=200)

    parts = []
    for i, img_bytes in enumerate(images):
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

    prompt_text = f"""Extract structured data from this document image(s) according to the JSON schema below.

## JSON Schema
```json
{schema_json}
```

## Instructions
- Extract ALL fields defined in the schema from the document
- Return ONLY valid JSON matching the schema — no explanation, no markdown code fences
- For fields not found in the document, use null
- For array fields, include ALL matching items found
- Be precise: copy exact values (names, numbers, dates, emails, phone numbers)
- For nested objects, include all sub-fields
"""

    if schema_name == "resume":
        prompt_text += """
## Resume Guidelines
- Extract ALL work experience entries, education entries, publications, certifications
- For skills: if organized by category, use object format {"category": ["skill1", "skill2"]}; if flat list, use array format
- For dates: use the format as shown in the document
- isCurrent should be true only if the position is clearly current
- personalStatement: extract any summary/objective/profile section
- For workExperience category: only set if work is explicitly categorized
- Read ALL text carefully from the image, including small print
"""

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


def extract_long_document(doc_text, schema, schema_name, client, SafetyBlockedError):
    """Extract from very long documents using focused prompting."""
    resolved = resolve_schema_refs(schema) if "$defs" in schema else schema
    schema_json = json.dumps(resolved, indent=2)

    # For credit agreements, key info is usually in first ~30 pages and last few
    if schema_name == "credit_agreement":
        # Take first 60k chars and last 20k chars
        if len(doc_text) > 80000:
            doc_text = doc_text[:60000] + "\n\n[... middle sections omitted ...]\n\n" + doc_text[-20000:]

    # For research papers, truncate but keep beginning and references at end
    elif schema_name == "research":
        if len(doc_text) > 120000:
            doc_text = doc_text[:80000] + "\n\n[... middle sections omitted ...]\n\n" + doc_text[-40000:]

    prompt = build_extraction_prompt(doc_text, schema_json, schema_name)

    try:
        response = client.generate(prompt, temperature=0, max_tokens=16384)
        return parse_json_response(response)
    except SafetyBlockedError:
        print(f"    Safety blocked")
        return {}


def extract_document(item, client, SafetyBlockedError):
    """Extract structured data from a single document."""
    pdf_path = CHALLENGE_DIR / item["pdf_path"]
    schema_path = CHALLENGE_DIR / item["schema_path"]
    schema_name = item["schema_name"]

    with open(schema_path) as f:
        schema = json.load(f)

    # Handle resume schema which has extra wrapper
    actual_schema = schema.get("schema_definition", schema)

    # Check if PDF has extractable text
    doc_text = extract_pdf_text(str(pdf_path))
    has_text = len(doc_text.strip()) > 100

    if not has_text:
        # Image-based PDF - use vision
        print(f"    Using vision extraction (no text in PDF)")
        resolved = resolve_schema_refs(actual_schema) if "$defs" in actual_schema else actual_schema
        schema_json = json.dumps(resolved, indent=2)
        return extract_with_vision(str(pdf_path), schema_json, schema_name, client)

    # Text-based extraction
    if schema_name == "10kq":
        return extract_10kq_by_section(doc_text, actual_schema, client, SafetyBlockedError)
    elif len(doc_text) > 80000 or schema_name in ("credit_agreement", "research"):
        return extract_long_document(doc_text, actual_schema, schema_name, client, SafetyBlockedError)
    else:
        # Standard extraction for shorter docs (swimming, short resumes)
        resolved = resolve_schema_refs(actual_schema) if "$defs" in actual_schema else actual_schema
        schema_json = json.dumps(resolved, indent=2)
        prompt = build_extraction_prompt(doc_text, schema_json, schema_name)
        try:
            response = client.generate(prompt, temperature=0, max_tokens=32768)
            return parse_json_response(response)
        except SafetyBlockedError:
            print(f"    Safety blocked")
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
    print(f"Total tasks: {len(test_items)}, already done: {len(done_ids)}")

    # Initialize Gemini client
    from shared.gemini import GeminiClient, SafetyBlockedError
    client = GeminiClient()

    for item in test_items:
        if item["id"] in done_ids:
            continue

        print(f"  Processing: {item['id']} (schema: {item['schema_name']})")
        extracted = extract_document(item, client, SafetyBlockedError)

        prediction = {
            "id": item["id"],
            "extracted": extracted,
        }

        with open(output_path, "a") as f:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f.flush()

        print(f"  Done: {item['id']}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
