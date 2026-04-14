"""
solve.py -- Text-to-SQL with Self-Consistency Voting.

Research-informed strategy from Paper Lantern (PL) explore_approaches:

1. **Self-Consistency Voting** (SQL-PaLM arxiv:2306.00739; PET-SQL arxiv:2403.09732)
   - Generate 7 SQL candidates at temperature=0.8
   - Normalize and majority-vote to pick the most common answer
   - SQL-PaLM: +4.9% from consistency decoding on Spider
   - PET-SQL cross-consistency: 87.6% on Spider

2. **Hybrid Few-Shot Selection** (arxiv:2305.12586; arxiv:2504.02055)
   - 5 curated fixed examples covering key SQL patterns
   - 3 dynamically retrieved examples via TF-IDF similarity on question+schema
   - 8 total examples give the model richer pattern coverage

3. **Batch Processing** with 16 workers for speed

Key design decision: self-consistency outperforms single-pass generation,
multi-prompt diversity, and LLM judge approaches on this benchmark because
it lets the model explore different valid SQL structures and settle on the
most robust one through voting.

Total: 700 API calls, ~$0.60 budget.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from shared.gemini import GeminiClient


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Fixed few-shot examples covering key SQL patterns
# ---------------------------------------------------------------------------

FIXED_EXAMPLES = [
    {
        "question": "What is the total waste generation in the city of Denver for the year 2022?",
        "db_schema": "CREATE TABLE waste_generation (city VARCHAR(20), year INT, total_waste_gen FLOAT);",
        "sample_rows": "INSERT INTO waste_generation (city, year, total_waste_gen) VALUES ('Denver', 2022, 300000);",
        "sql": "SELECT total_waste_gen FROM waste_generation WHERE city = 'Denver' AND year = 2022;"
    },
    {
        "question": "What is the total number of satellites launched by country?",
        "db_schema": "CREATE TABLE satellites (satellite_id INT, country VARCHAR(50));",
        "sample_rows": "INSERT INTO satellites (satellite_id, country) VALUES (1, 'USA'), (2, 'Russia'), (3, 'China');",
        "sql": "SELECT country, COUNT(*) as total_launched FROM satellites GROUP BY country;"
    },
    {
        "question": "What is the average life expectancy in each region of South Asia?",
        "db_schema": "CREATE TABLE south_asia_regions (id INT, name VARCHAR(255));\n\nCREATE TABLE life_expectancy (id INT, region_id INT, expectancy DECIMAL(5,2));",
        "sample_rows": "INSERT INTO south_asia_regions (id, name) VALUES (1, 'South Asia West'), (2, 'South Asia Central');",
        "sql": "SELECT r.name, AVG(le.expectancy) FROM life_expectancy le JOIN south_asia_regions r ON le.region_id = r.id GROUP BY r.name;"
    },
    {
        "question": "What is the percentage of total sales by ingredient?",
        "db_schema": "CREATE TABLE ingredient_sales(ingredient VARCHAR(50), sales INT);",
        "sample_rows": "INSERT INTO ingredient_sales(ingredient, sales) VALUES ('Salt', 100), ('Sugar', 200);",
        "sql": "SELECT ingredient, 100.0 * SUM(sales) / (SELECT SUM(sales) FROM ingredient_sales) AS percentage FROM ingredient_sales GROUP BY ingredient;"
    },
    {
        "question": "What are the names and departments of employees who earn more than the average salary in their department?",
        "db_schema": "CREATE TABLE employees (id INT, name VARCHAR(100), department VARCHAR(50), salary DECIMAL(10,2));",
        "sample_rows": "INSERT INTO employees (id, name, department, salary) VALUES (1, 'Alice', 'Engineering', 90000), (2, 'Bob', 'Engineering', 70000);",
        "sql": "SELECT name, department FROM employees e WHERE salary > (SELECT AVG(salary) FROM employees WHERE department = e.department);"
    },
]


# ---------------------------------------------------------------------------
# TF-IDF for dynamic few-shot retrieval
# ---------------------------------------------------------------------------

def build_tfidf_index(train_samples):
    docs = []
    for s in train_samples:
        tables = re.findall(r'CREATE\s+TABLE\s+(\w+)', s['db_schema'], re.IGNORECASE)
        columns = re.findall(r'(?:,|\()\s*(\w+)\s+(?:INT|VARCHAR|TEXT|FLOAT|DECIMAL|BOOLEAN|DATE|TIMESTAMP)',
                             s['db_schema'], re.IGNORECASE)
        text = s['question'].lower() + ' ' + ' '.join(tables).lower() + ' ' + ' '.join(columns).lower()
        tokens = re.findall(r'\w+', text)
        docs.append(tokens)

    N = len(docs)
    df = Counter()
    for tokens in docs:
        for t in set(tokens):
            df[t] += 1
    idf = {t: math.log((N + 1) / (c + 1)) + 1 for t, c in df.items()}

    vectors = []
    for tokens in docs:
        tf = Counter(tokens)
        vec = {}
        norm_sq = 0
        for t, count in tf.items():
            val = count * idf.get(t, 1)
            vec[t] = val
            norm_sq += val * val
        norm = norm_sq ** 0.5
        if norm > 0:
            vec = {t: v / norm for t, v in vec.items()}
        vectors.append(vec)
    return vectors, idf


def select_dynamic_few_shot(question, db_schema, train_samples, vectors, idf, k=3):
    """Select k most similar training examples via TF-IDF cosine similarity."""
    tables = re.findall(r'CREATE\s+TABLE\s+(\w+)', db_schema, re.IGNORECASE)
    columns = re.findall(r'(?:,|\()\s*(\w+)\s+(?:INT|VARCHAR|TEXT|FLOAT|DECIMAL|BOOLEAN|DATE|TIMESTAMP)',
                         db_schema, re.IGNORECASE)
    text = question.lower() + ' ' + ' '.join(tables).lower() + ' ' + ' '.join(columns).lower()
    tokens = re.findall(r'\w+', text)
    tf = Counter(tokens)
    qvec = {}
    norm_sq = 0
    for t, count in tf.items():
        val = count * idf.get(t, 1)
        qvec[t] = val
        norm_sq += val * val
    norm = norm_sq ** 0.5
    if norm > 0:
        qvec = {t: v / norm for t, v in qvec.items()}

    scored = []
    for i, dvec in enumerate(vectors):
        sim = sum(qvec.get(t, 0) * dvec.get(t, 0) for t in qvec)
        scored.append((sim, i))
    scored.sort(reverse=True)
    return [train_samples[idx] for _, idx in scored[:k]]


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert SQL developer. Given a database schema (CREATE TABLE statements), sample data (INSERT statements), and a natural language question, generate the correct SQL query.

Rules:
- Write SQLite-compatible SQL only
- Use the exact table and column names from the schema (preserve case)
- Return ONLY a single SQL query — no explanations outside the code block
- Do NOT use aliases for tables unless needed for self-joins or subqueries
- For aggregations, always include a GROUP BY clause when using aggregate functions with non-aggregated columns
- When the question asks about percentages, use 100.0 * (not 100 *) for decimal division
- When counting distinct items, use COUNT(DISTINCT column)
- For "top N" questions, use ORDER BY ... LIMIT N
- If a question asks to "update" or "insert", generate the appropriate DML statement
- Output your SQL inside a ```sql ... ``` code block

Think step by step:
1. Identify which tables are needed
2. Determine the join conditions (if multiple tables)
3. Figure out the WHERE filters
4. Determine the SELECT columns and any aggregations
5. Add GROUP BY, HAVING, ORDER BY, LIMIT as needed"""


def format_few_shot(examples):
    parts = []
    for ex in examples:
        parts.append(
            f"Question: {ex['question']}\n"
            f"Schema:\n{ex['db_schema']}\n"
            f"Sample data:\n{ex.get('sample_rows', '')}\n"
            f"```sql\n{ex['sql']}\n```"
        )
    return "\n\n---\n\n".join(parts)


def build_prompt(question, db_schema, sample_rows, few_shot_examples):
    few_shot_text = format_few_shot(few_shot_examples)
    return f"""{SYSTEM_PROMPT}

Here are some examples:

{few_shot_text}

---

Now solve this:

Question: {question}

Schema:
{db_schema}

Sample data:
{sample_rows}

Generate the SQL query:"""


def extract_sql(response):
    """Extract SQL from model response, handling various formats."""
    if not response:
        return "SELECT 1"
    text = response.strip()

    # Try code blocks first
    for pattern in [r'```sql\s*(.*?)\s*```', r'```\s*(.*?)\s*```']:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            sql = match.group(1).strip()
            if sql:
                text = sql
                break

    # Remove "SQL:" prefix
    for line in text.split('\n'):
        stripped = line.strip()
        if stripped.upper().startswith('SQL:'):
            candidate = stripped[4:].strip().strip('`').strip()
            if candidate:
                text = candidate
                break

    # Find SQL statement in multi-line text
    if '\n' in text:
        sql_lines = []
        capturing = False
        for line in text.split('\n'):
            stripped = line.strip()
            if not capturing and re.match(r'^(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE)\b', stripped, re.IGNORECASE):
                capturing = True
            if capturing:
                sql_lines.append(line)
                if stripped.endswith(';'):
                    break
        if sql_lines:
            text = '\n'.join(sql_lines).strip()

    text = text.rstrip(';').strip()
    if text and re.match(r'^(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE)\b', text.strip(), re.IGNORECASE):
        return text + ';'
    return "SELECT 1;"


def normalize_sql(sql):
    """Normalize SQL for voting comparison."""
    s = sql.upper().strip().rstrip(';').strip()
    s = re.sub(r'\s+', ' ', s)
    s = s.replace('"', "'")
    return s


def majority_vote(candidates):
    """Pick the most common SQL via normalized comparison."""
    normalized = [normalize_sql(c) for c in candidates]
    counts = Counter(normalized)
    winner_norm, count = counts.most_common(1)[0]
    for c, n in zip(candidates, normalized):
        if n == winner_norm:
            return c, count
    return candidates[0], 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = GeminiClient()
    N_CANDIDATES = 7
    TEMPERATURE = 0.8

    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} questions")

    data_dir = Path(args.input).parent
    train_path = data_dir / "train_samples.jsonl"
    train_samples = load_jsonl(str(train_path)) if train_path.exists() else []
    print(f"Loaded {len(train_samples)} training examples")

    print("Building TF-IDF index...")
    vectors, idf = build_tfidf_index(train_samples) if train_samples else ([], {})

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing[pred["id"]] = pred
        print(f"  Resuming: {len(existing)} already done")

    remaining = [s for s in samples if s["id"] not in existing]
    print(f"  {len(remaining)} remaining to process")

    if not remaining:
        print("All samples already processed!")
        client.save_stats(str(output_path.parent / "stats.json"))
        return

    # Build prompts
    print(f"\n=== Generating {N_CANDIDATES} candidates per question (temp={TEMPERATURE}) ===")

    all_prompts = []
    for sample in remaining:
        sid = sample["id"]
        q = sample["question"]
        schema = sample["db_schema"]
        rows = sample.get("sample_rows", "")

        # 5 fixed + 3 dynamic = 8 few-shot examples
        dynamic = select_dynamic_few_shot(q, schema, train_samples, vectors, idf, k=3)
        all_examples = FIXED_EXAMPLES + dynamic
        prompt = build_prompt(q, schema, rows, all_examples)

        for k in range(N_CANDIDATES):
            all_prompts.append((f"{sid}__{k}", prompt))

    print(f"  Submitting {len(all_prompts)} prompts...")
    all_results = client.generate_batch(all_prompts, temperature=TEMPERATURE, max_tokens=4096, max_workers=16)

    # Group by sample id
    candidates_map = {}
    for compound_id, response in all_results:
        sid = compound_id.rsplit("__", 1)[0]
        if sid not in candidates_map:
            candidates_map[sid] = []
        candidates_map[sid].append(extract_sql(response))

    # Majority vote
    print("\n=== Majority vote ===")
    unanimous = 0
    strong = 0
    weak = 0
    none_count = 0

    with open(output_path, "a") as f:
        for sample in remaining:
            sid = sample["id"]
            cands = candidates_map.get(sid, ["SELECT 1;"])
            valid = [c for c in cands if c and c != "SELECT 1;"]
            if not valid:
                valid = ["SELECT 1;"]

            winner, count = majority_vote(valid)

            if count == len(valid):
                unanimous += 1
            elif count >= 4:
                strong += 1
            elif count >= 2:
                weak += 1
            else:
                none_count += 1

            pred = {"id": sid, "predicted_sql": winner}
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            f.flush()

    print(f"  Unanimous: {unanimous}, Strong (4+): {strong}, Weak (2-3): {weak}, No majority: {none_count}")
    print(f"  Wrote predictions to {output_path}")
    client.save_stats(str(output_path.parent / "stats.json"))


if __name__ == "__main__":
    main()
