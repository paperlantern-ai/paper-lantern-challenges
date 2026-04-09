"""
Starter code for the structured extraction (schemas) challenge.

Baseline strategy: extract text from PDF, send text + schema to LLM in a single prompt,
ask for JSON output.

Usage:
    python extract.py --input data/test_samples.jsonl --output submissions/baseline/predictions.jsonl
"""

import argparse
import json
from pathlib import Path

# Find challenge root directory
CHALLENGE_DIR = Path(__file__).resolve().parent
while CHALLENGE_DIR.name != "extraction_schemas" and CHALLENGE_DIR != CHALLENGE_DIR.parent:
    CHALLENGE_DIR = CHALLENGE_DIR.parent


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
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF is required. Install with: pip install PyMuPDF")

    doc = fitz.open(pdf_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    return "\n\n".join(text_parts)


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

        # Extract text from PDF
        pdf_path = CHALLENGE_DIR / item["pdf_path"]
        doc_text = extract_pdf_text(str(pdf_path))

        # Load schema
        schema_path = CHALLENGE_DIR / item["schema_path"]
        with open(schema_path) as f:
            schema = json.load(f)

        # Single-pass extraction prompt
        prompt = f"""Extract structured data from the following document according to the JSON schema below.

## JSON Schema
```json
{json.dumps(schema, indent=2)}
```

## Document Text
{doc_text}

## Instructions
- Extract ALL fields defined in the schema from the document
- Return ONLY valid JSON matching the schema — no explanation, no markdown
- For fields not found in the document, use null
- For array fields, include all matching items found
- Be precise: copy exact values from the document (names, numbers, dates)
"""

        try:
            response = client.generate(prompt, temperature=0, max_tokens=8192)

            # Try to parse JSON from response
            extracted = None
            # Strip markdown code fences if present
            text = response.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                lines = lines[1:]  # Remove opening fence
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]  # Remove closing fence
                text = "\n".join(lines)

            try:
                extracted = json.loads(text)
            except json.JSONDecodeError:
                # Try to find JSON in the response
                import re
                json_match = re.search(r'\{[\s\S]*\}', text)
                if json_match:
                    try:
                        extracted = json.loads(json_match.group())
                    except json.JSONDecodeError:
                        extracted = {}
                else:
                    extracted = {}

        except SafetyBlockedError:
            print(f"  Safety blocked: {item['id']}")
            extracted = {}

        prediction = {
            "id": item["id"],
            "extracted": extracted,
        }

        with open(output_path, "a") as f:
            f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f.flush()

        print(f"  Extracted: {item['id']}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(str(stats_path))
    print(f"\nDone. Stats saved to {stats_path}")


if __name__ == "__main__":
    main()
