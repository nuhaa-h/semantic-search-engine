# Human Rights Semantic Search

A semantic search engine over a collection of international human-rights
documents (conventions, declarations, protocols, and statutes), built with
LangChain. Given a natural-language query, it retrieves the most relevant
text chunks by meaning rather than keyword overlap.

## How it works

1. **Source data** — `data/human_rights_links-2.csv` lists the `URL` and
   `Title` of each document to index.
2. **Ingestion** (`ingest.py`)
   - Downloads each webpage (`search_engine.py: load_human_rights_documents`),
     strips scripts/nav/forms with BeautifulSoup, and extracts clean text.
   - Successful downloads are cached under `data/raw/` (keyed by a hash of
     the URL) so re-running ingestion doesn't re-fetch every page from the
     network. Transient network errors are retried with exponential
     backoff (`tenacity`) before a page is marked failed.
   - Splits each document into overlapping chunks with LangChain's
     `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 200).
   - Embeds chunks with a local sentence-transformers model
     (`all-MiniLM-L6-v2`) via `langchain-huggingface`, and persists them to
     a `Chroma` vector store (`chroma_db/`).
3. **Search** (`search_engine.py: semantic_search`)
   - Embeds the query with the same model and runs similarity search
     against the Chroma store, returning the top-k chunks with relevance
     scores.
4. **UI** (`app.py`)
   - A Streamlit app for entering a query, choosing how many results to
     show, and viewing each matching chunk with its source title, link,
     and relevance score.

Any page that fails to download (timeout, 404, etc.) is logged to
`failed_urls.csv` after ingestion, rather than aborting the whole run.

## Setup

```bash
pip install -r requirements.txt

# Build the vector database (run once, or whenever the CSV changes)
python ingest.py

# Launch the search UI
streamlit run app.py
```

## Example queries

- "What protections exist against discrimination toward women?"
- "Rights of a child in armed conflict"
- "Freedom of expression and its limitations"

## Project structure

```
data/human_rights_links-2.csv   # source list of documents (URL, Title)
data/raw/                       # cached raw HTML per URL (gitignored)
ingest.py                       # builds the Chroma vector database
search_engine.py                # scraping, chunking, embedding, and search logic
app.py                          # Streamlit UI
chroma_db/                      # persisted vector store (gitignored, rebuilt via ingest.py)
requirements.txt                # pinned dependencies
```

## Notes

- Embeddings run locally (no API key required) via
  `sentence-transformers/all-MiniLM-L6-v2`.
- Relevance scores come from Chroma's cosine-similarity-based scoring and
  are best read as a relative ranking rather than a calibrated confidence
  percentage.
