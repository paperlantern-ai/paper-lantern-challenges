# Baseline Extraction Approach

## Observations

### Schema Complexity
- **10kq** (finance): Most complex — 56+ metric arrays across 5 sections (meta, income_statement, balance_sheet, cash_flow_statement, other_disclosures). Each metric is an array of structured metric_entry objects with 7 fields. Uses JSON Schema $refs extensively.
- **credit_agreement** (finance): Relatively simple — ~14 fields across parties and terms sections. Mostly strings with one nested loan_commitment object.
- **research** (academic): Moderate — 10 fields with authors array being the main complex structure, plus long citation lists.
- **resume** (hiring): Diverse — 10 top-level fields with multiple array types. Skills field has flexible type (array OR grouped object).
- **swimming** (sport): Deepest nesting (5 levels) — age_groups → results → athlete_details. Lots of tabular data.

### Document Characteristics
- **Image-based PDFs**: 5 of 7 resume PDFs contain no extractable text (scanned images). Require vision-based extraction.
- **Very long documents**: Credit agreements (100-500K chars, 100-200+ pages) and some research papers (up to 860K chars). Far too long for a single prompt.
- **Financial tables**: 10-Q filings have dense tables with numbers scattered across 40-80 pages.
- **Small documents**: Swimming results are only 1-4 pages with structured tabular data.

## Extraction Strategy

### 1. Schema Decomposition (10kq)
Split the 10kq schema into 5 independent sections and extract each separately. This reduces prompt complexity and allows the model to focus on one financial statement at a time. Each section gets its own API call with the truncated document text and only the relevant schema fields.

### 2. Vision-Based Extraction (image PDFs)
For PDFs with no extractable text, render pages as images at 200 DPI and send them directly to Gemini's vision API. This handles scanned resumes and other image-based documents.

### 3. Smart Text Truncation (long documents)
- Credit agreements: Keep first 60K chars (cover page, definitions, key terms) and last 20K chars (signature pages, governing law)
- Research papers: Keep first 80K chars (title, abstract, authors, body) and last 40K chars (references)
- 10kq: Truncate to 120K chars keeping beginning and end

### 4. Schema-Specific Prompting
Each schema type gets tailored instructions:
- Financial data: explicit metric_entry structure, scale/unit conventions, data_period format
- Credit agreements: date formats, currency codes, maturity date calculation
- Swimming: rank/time formats, record types, athlete detail structure
- Resumes: skills format flexibility, isCurrent logic, category usage
- Research: author structure, publication type enum, citation extraction

### 5. $ref Resolution
The 10kq schema uses JSON Schema $refs extensively. These are resolved inline before sending to the model so it sees concrete field definitions rather than references.

### 6. Robust JSON Parsing
Multiple fallback strategies for parsing LLM JSON output:
- Direct parse
- Strip markdown code fences
- Find outermost JSON object/array
- Fix trailing commas

## Handling Nested Structures, Arrays, and Missing Fields
- **Nested objects**: Included in the schema sent to the model; instructions emphasize extracting all sub-fields
- **Arrays**: Instructions emphasize extracting ALL items; higher max_tokens (16384) to avoid truncation
- **Missing fields**: Instructions specify using null for missing fields, empty arrays [] for absent metrics

## Alternatives Considered
- **OCR with pytesseract**: Considered for image PDFs but Gemini vision is more accurate and doesn't require OCR installation
- **Full document chunking with retrieval**: Considered chunking + embedding for long docs, but focused truncation (beginning + end) covers the key sections adequately for most schemas
- **Per-field extraction**: Too many API calls for schemas with 50+ fields; section-level decomposition is a better granularity tradeoff
- **Schema validation and retry**: Could validate output against schema and retry failures, but adds complexity and cost; may be worth exploring in future iterations
