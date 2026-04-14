"""
setup.py -- Download and prepare data for the structured extraction (schemas) challenge.

Clones the ExtractBench repo, organizes documents and schemas, creates
test_samples.jsonl manifest, and hides gold labels in .eval/.

Usage:
    python setup.py
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
EVAL_DIR = Path(__file__).parent / ".eval"

REPO_URL = "https://github.com/ContextualAI/extract-bench.git"


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    # Check if already set up
    expected = [DATA_DIR / "test_samples.jsonl"]
    if all(f.exists() for f in expected):
        print("Data already set up. Delete data/ to re-run.")
        return

    # Clone ExtractBench
    print("Cloning ExtractBench repository...")
    tmp_dir = tempfile.mkdtemp()
    repo_dir = os.path.join(tmp_dir, "extract-bench")

    result = subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, repo_dir],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"Failed to clone ExtractBench: {result.stderr}")
        print("You can manually clone it and re-run setup.")
        return

    dataset_dir = Path(repo_dir) / "dataset"
    if not dataset_dir.exists():
        print(f"Dataset directory not found at {dataset_dir}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    # Create data directories
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "documents").mkdir(exist_ok=True)
    (DATA_DIR / "schemas").mkdir(exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Walk the dataset directory to find all PDF + gold pairs
    test_samples = []
    gold_records = []

    for domain_dir in sorted(dataset_dir.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name  # e.g., "finance", "academic", "hiring", "sport"

        for schema_dir in sorted(domain_dir.iterdir()):
            if not schema_dir.is_dir():
                continue
            schema_name = schema_dir.name  # e.g., "10kq", "credit_agreement"

            # Copy schema file
            schema_file = schema_dir / f"{schema_name}-schema.json"
            if not schema_file.exists():
                # Try alternate naming
                schema_files = list(schema_dir.glob("*-schema.json")) + list(schema_dir.glob("*schema*.json"))
                if schema_files:
                    schema_file = schema_files[0]
                else:
                    print(f"  WARNING: No schema file found in {schema_dir}")
                    continue

            dest_schema = DATA_DIR / "schemas" / schema_file.name
            shutil.copy2(schema_file, dest_schema)

            # Find PDF + gold pairs
            pdf_gold_dir = schema_dir / "pdf+gold"
            if not pdf_gold_dir.exists():
                print(f"  WARNING: No pdf+gold directory in {schema_dir}")
                continue

            # Create document subdirectory
            doc_dest_dir = DATA_DIR / "documents" / domain / schema_name
            doc_dest_dir.mkdir(parents=True, exist_ok=True)

            for pdf_file in sorted(pdf_gold_dir.glob("*.pdf")):
                doc_name = pdf_file.stem  # e.g., "ADP", "Cisco"
                doc_id = f"{domain}_{schema_name}_{doc_name}"

                # Copy PDF to data/documents/
                dest_pdf = doc_dest_dir / pdf_file.name
                shutil.copy2(pdf_file, dest_pdf)

                # Find matching gold JSON
                gold_file = pdf_gold_dir / f"{doc_name}.gold.json"
                if not gold_file.exists():
                    # Try alternate naming
                    gold_files = list(pdf_gold_dir.glob(f"{doc_name}*.gold.json"))
                    if gold_files:
                        gold_file = gold_files[0]
                    else:
                        print(f"  WARNING: No gold file for {doc_name} in {pdf_gold_dir}")
                        continue

                # Read gold data
                with open(gold_file) as f:
                    gold_data = json.load(f)

                # Relative paths from challenge directory
                rel_pdf = str(dest_pdf.relative_to(Path(__file__).parent))
                rel_schema = str(dest_schema.relative_to(Path(__file__).parent))

                test_samples.append({
                    "id": doc_id,
                    "schema_name": schema_name,
                    "domain": domain,
                    "pdf_path": rel_pdf,
                    "schema_path": rel_schema,
                })

                gold_records.append({
                    "id": doc_id,
                    "gold": gold_data,
                })

    # Write test_samples.jsonl
    write_jsonl(DATA_DIR / "test_samples.jsonl", test_samples)

    # Write ground truth (hidden)
    write_jsonl(EVAL_DIR / "ground_truth.jsonl", gold_records)

    # Clean up
    shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nSetup complete!")
    print(f"  data/documents/          — {len(test_samples)} PDF files across {len(set(s['domain'] for s in test_samples))} domains")
    print(f"  data/schemas/            — {len(set(s['schema_name'] for s in test_samples))} schema files")
    print(f"  data/test_samples.jsonl  — {len(test_samples)} extraction tasks")
    print(f"  .eval/ground_truth.jsonl — hidden gold labels")

    # Print summary by domain/schema
    from collections import Counter
    by_schema = Counter(s["schema_name"] for s in test_samples)
    for schema, count in sorted(by_schema.items()):
        print(f"    {schema}: {count} documents")


if __name__ == "__main__":
    main()
