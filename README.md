# Human Rights Semantic Search & RAG

A Retrieval-Augmented Generation (RAG) application over a collection of
international human-rights documents (conventions, declarations,
protocols, and statutes), built with LangChain. Given a natural-language
question, it retrieves the most relevant text chunks by meaning and uses
an LLM (Groq) to generate an answer grounded in that retrieved context.
The underlying semantic search (retrieval only, no generation) is still
available as a separate mode.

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
4. **Generation** (`rag.py: generate_answer`)
   - Runs the same `semantic_search` retrieval step, then formats the
     retrieved chunks (tagged with their source titles) into a context
     block.
   - Passes the context and the user's question to a Groq-hosted LLM
     (`llama-3.3-70b-versatile`) through a LangChain prompt (LCEL:
     `prompt | llm`).
   - The prompt instructs the model to answer only from the provided
     context and to say it doesn't know rather than guess if the
     context is insufficient — this keeps the answer grounded instead
     of relying on the model's own background knowledge.
   - Returns the generated answer together with the source chunks used,
     so every answer stays traceable back to its documents.
5. **UI** (`app.py`)
   - A Streamlit app with two modes: **Generated answer (RAG)**, which
     shows the LLM's answer plus the sources it was grounded in, and
     **Raw chunks (semantic search)**, which shows the retrieved chunks
     directly without generation. Both let you choose how many chunks
     to retrieve and show each chunk's source title, link, and
     relevance score.

Any page that fails to download (timeout, 404, etc.) is logged to
`failed_urls.csv` after ingestion, rather than aborting the whole run.

## Setup

```bash
pip install -r requirements.txt

# Add your Groq API key
cp .env.example .env
# then edit .env and set GROQ_API_KEY=your-key-here
# (get a free key at https://console.groq.com/keys)

# Build the vector database (run once, or whenever the CSV changes)
python ingest.py

# Launch the app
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
rag.py                          # RAG: retrieval + Groq LLM answer generation
app.py                          # Streamlit UI (RAG mode + raw semantic search mode)
chroma_db/                      # persisted vector store (gitignored, rebuilt via ingest.py)
.env.example                    # expected environment variables (copy to .env)
requirements.txt                # pinned dependencies
```

## Notes

- Embeddings run locally (no API key required) via
  `sentence-transformers/all-MiniLM-L6-v2`. Only the generation step
  (`rag.py`) calls an external API (Groq), and only after retrieval has
  already happened locally.
- Relevance scores come from Chroma's cosine-similarity-based scoring and
  are best read as a relative ranking rather than a calibrated confidence
  percentage.
- The RAG prompt explicitly restricts the model to the retrieved context
  and instructs it to say it doesn't know rather than answer from its
  own training data — this is what makes the answer "grounded" rather
  than a generic LLM response.
