# Human Rights Semantic Search & RAG

A Retrieval-Augmented Generation (RAG) application over a collection of
international human-rights documents (conventions, declarations,
protocols, and statutes), built with LangChain. Given a natural-language
question, it retrieves the most relevant text chunks by meaning and uses
an LLM (Groq) to generate an answer grounded in that retrieved context.
The chatbot is conversational — it remembers earlier turns and can
answer follow-up questions ("what about its enforcement?") without the
user repeating themselves — and supports multiple retrieval techniques
beyond plain similarity search. The underlying semantic search
(retrieval only, no generation) is still available as a separate mode.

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
3. **Retrieval** (`search_engine.py`) — three interchangeable retrieval
   techniques, selectable per query:
   - `semantic_search` — baseline: embeds the query and runs cosine
     similarity search against Chroma, returning the top-k chunks with
     relevance scores.
   - `mmr_search` — Maximal Marginal Relevance. Pulls a larger candidate
     pool (`fetch_k`) and re-ranks it to balance relevance against
     redundancy, so the result set isn't dominated by several
     near-duplicate chunks from the same passage. MMR doesn't produce a
     comparable relevance score, so scores show as N/A for this method.
   - `multi_query_search` — asks the LLM to reword the question a few
     different ways, runs similarity search for the original question
     and every variant, then merges results by chunk and keeps the best
     score seen for each. This improves recall when the user's wording
     doesn't closely match the vocabulary used in the source documents.
   - `compare_retrieval.py` runs a handful of sample queries through all
     three methods and prints their rankings and overlap with the
     baseline — see [Retrieval comparison](#retrieval-comparison) below.
4. **Conversational memory + generation** (`rag.py: generate_answer`)
   - Accepts the conversation so far (`chat_history`) alongside the new
     question. The chatbot keeps the most recent `MAX_HISTORY_MESSAGES`
     (6) messages, bounding token usage in long conversations.
   - **Question condensing**: before retrieval, a follow-up question is
     rewritten into a standalone question using the recent history (e.g.
     "What is CEDAW?" → "What enforcement mechanism does it have?"
     becomes "What enforcement mechanism does the Convention on the
     Elimination of All Forms of Discrimination Against Women have?").
     Retrieval runs against this standalone question — an unresolved
     "it" embeds poorly and retrieves unrelated chunks, so this step is
     what makes follow-up questions actually work.
   - Retrieves chunks with the selected technique, then formats them
     (tagged with their source titles) into a context block.
   - Passes the conversation history, the context, and the current
     question to a Groq-hosted LLM (`llama-3.3-70b-versatile`) through a
     LangChain prompt (LCEL: `prompt | llm`). The history keeps the
     model's phrasing coherent turn-to-turn; the prompt still instructs
     it to answer only from the retrieved context and say it doesn't
     know rather than guess if the context is insufficient, so answers
     stay grounded instead of drifting to the model's own background
     knowledge as the conversation grows.
   - Returns the generated answer, the source chunks used, and the
     standalone question that was actually searched for.
5. **UI** (`app.py`)
   - A Streamlit chat app with two modes: **Chat (RAG)**, a multi-turn
     conversation (`st.chat_message`/`st.chat_input`) that remembers
     prior turns for the session and shows the sources behind each
     answer in an expander, and **Raw chunks (semantic search)**, a
     single-shot search with no memory or generation. The sidebar lets
     you pick the retrieval method, how many chunks to retrieve, and
     clear the conversation.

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
- Follow-up: after asking about a specific convention, try "What
  enforcement mechanism does it have?" — the chatbot resolves "it" from
  the prior turn before searching.

## Retrieval comparison

`python compare_retrieval.py` runs a fixed set of sample queries through
all three retrieval methods and reports each method's top chunks and
their overlap with the baseline. Example findings from a real run
against this document collection:

- **Baseline similarity search** does well on queries that share
  vocabulary with the source text (e.g. "Rights of a child in armed
  conflict" → all 4 top chunks from the actual Optional Protocol on
  children in armed conflict), but for vaguer or differently-worded
  queries (e.g. "Freedom of expression and its limitations") its top
  relevance scores are noticeably lower (~0.29–0.40), a sign the
  wording doesn't closely match the source phrasing.
- **MMR** kept 1 of the top chunks from CEDAW for the discrimination
  query but swapped the rest for chunks from *different* documents
  (Declaration on the Elimination of Violence against Women, Convention
  against Discrimination in Education) instead of 3 more CEDAW chunks —
  useful when a user wants breadth across sources rather than depth on
  one convention, at the cost of sometimes dropping a highly relevant
  duplicate-passage chunk.
- **Multi-query retrieval** consistently raised the top relevance
  scores (e.g. 0.585 → 0.624 for the discrimination query, 0.395 → 0.470
  for freedom of expression) by rewording the query into phrasings that
  match the source documents more closely, and for the refugee query it
  surfaced entirely different, higher-scoring chunks (0.597–0.561 vs.
  baseline's 0.545–0.488) that the baseline missed. This came at the
  cost of 3 extra LLM calls per query (one per reworded variant) and
  occasionally drifted into a related-but-different topic when the
  variants over-generalized the question (e.g. the freedom-of-expression
  query's variants leaned toward remedies/reparations from a different
  document).
- Overlap with baseline ranged from 0/4 to 4/4 depending on the query,
  confirming these techniques genuinely retrieve different chunks
  rather than just re-scoring the same ones — the "right" choice is
  query-dependent, which is why the retrieval method is selectable per
  query in the app rather than hardcoded.

## Project structure

```
data/human_rights_links-2.csv   # source list of documents (URL, Title)
data/raw/                       # cached raw HTML per URL (gitignored)
ingest.py                       # builds the Chroma vector database
search_engine.py                # scraping, chunking, embedding, and 3 retrieval techniques
rag.py                          # RAG: question condensing, retrieval, Groq LLM answer generation
app.py                          # Streamlit chat UI (RAG mode + raw semantic search mode)
compare_retrieval.py            # compares similarity/MMR/multi-query retrieval on sample queries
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
  percentage. MMR results show no score (N/A) since MMR selects for
  relevance-plus-diversity rather than ranking by a single similarity
  number.
- The RAG prompt explicitly restricts the model to the retrieved context
  and instructs it to say it doesn't know rather than answer from its
  own training data — this is what makes the answer "grounded" rather
  than a generic LLM response. Conversation history is only used to keep
  phrasing coherent across turns and to resolve follow-up questions; it
  is never treated as a source of factual content.
- Calling `generate_answer` costs at least 2 Groq calls (question
  condensing + final answer) once a conversation has history, and
  `multi_query` retrieval adds one more call to generate reworded
  query variants — factor this into API usage if you're on a rate-limited
  Groq tier.
