# Legal Assistant (LLM)

A starter Python project using Streamlit for UI, OpenAI for embeddings and chat, and Pinecone for vector storage. Designed as a RAG-style legal assistant.

## Quick start

1. **Copy `.env.sample` to `.env`** and fill your API keys (see **Environment & config** below).
2. **Install dependencies** and required extras:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Extract text from PDFs** (page-level JSON):

```bash
python -m scripts.text_extraction <input_dir> <output_dir>
# Example:
python -m scripts.text_extraction data/newacts data/extracted_pages
```

4. **Chunk by section** (creates `data/chunks/*.json` by default):

```bash
python -m scripts.chunking
# Default uses data/extracted_pages -> data/chunks. You can call the functions from Python if you need custom paths/overwrite behavior.
```

5. **Ingest chunks to your vector store** (embeddings + upsert):

```bash
python -m scripts.ingest --data-dir data/chunks --batch-size 50 --upsert-batch 100 --workers 4
# Dry run (no upsert): --skip-upsert
# Count only (do not call embeddings/upsert): --count-only
```

6. **Run the Streamlit app**:

```bash
streamlit run main.py
```

7. **Run tests**:

```bash
pytest -q
```

---

## Script summary

- **scripts.text_extraction** — Extracts page-level text from PDFs and writes cleaned JSON pages (learns headers/footers and removes TOC).
- **scripts.chunking** — Chunks cleaned page JSON into section-level chunks, enforces token size limits, and splits oversized sections safely.
- **scripts.ingest** — Reads chunk JSON, computes embeddings (streaming batch), and upserts vectors to Pinecone. Supports dry-run (`--skip-upsert`) and counting only (`--count-only`).
- **main.py (Streamlit app)** — RAG interface for querying the vector store and LLM.

## Environment & config

- Required env vars for ingestion with Pinecone:
  - `PINECONE_API_KEY` (required for upsert)
  - `PINECONE_INDEX_NAME` (defaults to `legal-assistant-index`)
  - `PINECONE_NAMESPACE` (defaults to `default`)

---

## Examples queries

- What is Section 1 of the Bharatiya Nagarik Suraksha Sanhita, 2023?
- Explain Section 12 of the Bharatiya Nagarik Suraksha Sanhita, 2023.
- What powers are granted under Section 35 of the Bharatiya Nagarik Suraksha Sanhita, 2023?
- Summarize Section 41 of the Bharatiya Nagarik Suraksha Sanhita, 2023.
- Which authority is responsible under Section 100 of the Bharatiya Nagarik Suraksha Sanhita, 2023?

- What is Section 1 of the Bharatiya Nyaya Sanhita, 2023?
- Explain the scope and application of Section 2 of the Bharatiya Nyaya Sanhita, 2023.
- What does Section 3 of the Bharatiya Nyaya Sanhita, 2023 provide?
- How does the Bharatiya Nyaya Sanhita, 2023 define the term "offence"?

- What is Section 1 of The Immigration and Foreigners Bill, 2025?
- Explain Section 2 of The Immigration and Foreigners Bill, 2025.
- What does Section 3 of The Immigration and Foreigners Bill, 2025 provide?

- What does the Indian Penal Code, 1860 state regarding theft?
- Explain the offence of robbery under the Indian Penal Code, 1860.
- What punishment is provided for criminal breach of trust under the Indian Penal Code, 1860?
