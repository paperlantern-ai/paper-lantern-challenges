"""
Baseline text-to-SQL solver using Gemini Flash 3.

Strategy:
- Zero-shot prompting with detailed instructions
- Include schema + sample rows in each prompt
- Ask model to reason about the query before generating SQL
- Extract SQL from fenced code block
- Use temperature=0 for deterministic outputs
"""

import argparse
import json
import re
import sys
from pathlib import Path

from shared.gemini import GeminiClient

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


FEW_SHOT_EXAMPLES = [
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


def build_prompt(question, db_schema, sample_rows):
    """Build the full prompt for a text-to-SQL task."""
    # Build few-shot section
    few_shot_parts = []
    for ex in FEW_SHOT_EXAMPLES:
        few_shot_parts.append(
            f"Question: {ex['question']}\n"
            f"Schema:\n{ex['db_schema']}\n"
            f"Sample data:\n{ex['sample_rows']}\n"
            f"```sql\n{ex['sql']}\n```"
        )
    few_shot_text = "\n\n---\n\n".join(few_shot_parts)

    prompt = f"""{SYSTEM_PROMPT}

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
    return prompt


def extract_sql(response):
    """Extract SQL from the model response."""
    if not response:
        return "SELECT 1"

    # Try to find SQL in code block
    patterns = [
        r'```sql\s*(.*?)\s*```',
        r'```\s*(.*?)\s*```',
    ]
    for pattern in patterns:
        match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
        if match:
            sql = match.group(1).strip()
            if sql:
                return sql

    # If no code block, try to find a SQL statement directly
    # Look for lines starting with SELECT, INSERT, UPDATE, DELETE, WITH, CREATE
    lines = response.strip().split('\n')
    sql_lines = []
    capturing = False
    for line in lines:
        stripped = line.strip()
        if not capturing and re.match(r'^(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE)\b', stripped, re.IGNORECASE):
            capturing = True
        if capturing:
            sql_lines.append(line)
            if stripped.endswith(';'):
                break

    if sql_lines:
        return '\n'.join(sql_lines).strip()

    # Last resort: return the whole response
    return response.strip()


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description="Generate SQL from natural language")
    parser.add_argument("--input", required=True, help="Path to test_samples.jsonl")
    parser.add_argument("--output", required=True, help="Path to write predictions.jsonl")
    args = parser.parse_args()

    client = GeminiClient()

    # Load test data
    samples = load_jsonl(args.input)
    print(f"Loaded {len(samples)} questions")

    # Resume support
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output_path.exists():
        for pred in load_jsonl(str(output_path)):
            existing.add(pred["id"])
        print(f"  Resuming: {len(existing)} already done")

    # Filter to remaining samples
    remaining = [s for s in samples if s["id"] not in existing]
    print(f"  {len(remaining)} remaining to process")

    if not remaining:
        print("All samples already processed!")
        stats_path = output_path.parent / "stats.json"
        client.save_stats(stats_path)
        return

    # Build prompts for batch processing
    prompt_pairs = []
    for sample in remaining:
        prompt = build_prompt(
            sample["question"],
            sample["db_schema"],
            sample.get("sample_rows", ""),
        )
        prompt_pairs.append((sample["id"], prompt))

    # Process in batches using concurrent API calls
    batch_size = 20
    with open(output_path, "a") as f:
        for batch_start in range(0, len(prompt_pairs), batch_size):
            batch = prompt_pairs[batch_start:batch_start + batch_size]
            print(f"  Processing batch {batch_start // batch_size + 1} ({len(batch)} samples)...")

            results = client.generate_batch(
                batch,
                temperature=0,
                max_tokens=4096,
                max_workers=8,
            )

            for sample_id, response in results:
                sql = extract_sql(response)
                # Clean up: remove trailing semicolons for consistency, then add one
                sql = sql.rstrip(';').strip() + ';' if sql.strip() else "SELECT 1;"
                pred = {"id": sample_id, "predicted_sql": sql}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()

            done = min(batch_start + batch_size, len(prompt_pairs))
            print(f"  Completed {done} / {len(prompt_pairs)}")

    print(f"Wrote predictions to {output_path}")

    # Save stats
    stats_path = output_path.parent / "stats.json"
    client.save_stats(stats_path)


if __name__ == "__main__":
    main()
