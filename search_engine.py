from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import List
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


# =========================
# Project configuration
# =========================

CSV_PATH = Path("data/human_rights_links-2.csv")

DATABASE_DIRECTORY = Path("chroma_db")
COLLECTION_NAME = "human_rights_documents"

RAW_HTML_CACHE_DIRECTORY = Path("data/raw")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

REQUEST_TIMEOUT = 20

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 "
        "(compatible; SemanticSearchInternshipProject/1.0)"
    )
}


# =========================
# Webpage loading functions
# =========================

def clean_webpage_text(html: str) -> str:
    """
    Extract readable text from a webpage.

    Removes scripts, styles, forms, and other elements that are
    usually not useful for semantic search.
    """
    soup = BeautifulSoup(html, "lxml")

    unwanted_tags = [
        "script",
        "style",
        "noscript",
        "iframe",
        "svg",
        "form",
        "button",
        "nav",
        "footer",
    ]

    for element in soup(unwanted_tags):
        element.decompose()

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.find("body")
        or soup
    )

    text = main_content.get_text(separator="\n")

    cleaned_lines = []

    for line in text.splitlines():
        cleaned_line = " ".join(line.split())

        if cleaned_line:
            cleaned_lines.append(cleaned_line)

    return "\n".join(cleaned_lines)


def _cache_path_for_url(url: str) -> Path:
    """
    Map a URL to a stable cache file path under RAW_HTML_CACHE_DIRECTORY.
    """
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()

    return RAW_HTML_CACHE_DIRECTORY / f"{digest}.html"


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(
        (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
    ),
)
def _fetch_webpage(url: str) -> str:
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    if not response.encoding:
        response.encoding = response.apparent_encoding

    return response.text


def download_webpage(url: str, use_cache: bool = True) -> str:
    """
    Download one webpage and return its HTML content.

    Successful downloads are cached under data/raw/ so re-running
    `python ingest.py` does not re-fetch every page from the network.
    Transient network errors (timeouts, connection errors) are retried
    with exponential backoff before giving up.
    """
    cache_path = _cache_path_for_url(url)

    if use_cache and cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    html = _fetch_webpage(url)

    if use_cache:
        RAW_HTML_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(html, encoding="utf-8")

    return html


def load_human_rights_documents(
    csv_path: Path = CSV_PATH,
) -> List[Document]:
    """
    Read the CSV file and download every linked human-rights webpage.

    Each webpage becomes one LangChain Document.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    required_columns = {"URL", "Title"}

    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            "The CSV must contain columns named URL and Title. "
            f"Found columns: {list(dataframe.columns)}"
        )

    documents: List[Document] = []
    failed_pages = []

    total_rows = len(dataframe)

    for index, row in dataframe.iterrows():
        url = str(row["URL"]).strip()
        title = str(row["Title"]).strip()

        if not url or url.lower() == "nan":
            print(f"[{index + 1}/{total_rows}] Skipped empty URL")
            continue

        if not title or title.lower() == "nan":
            title = "Untitled document"

        print(
            f"[{index + 1}/{total_rows}] "
            f"Loading: {title}"
        )

        try:
            html = download_webpage(url)
            webpage_text = clean_webpage_text(html)

            if len(webpage_text) < 100:
                raise ValueError(
                    "The extracted webpage text was too short."
                )

            content = (
                f"Document title: {title}\n\n"
                f"{webpage_text}"
            )

            document = Document(
                page_content=content,
                metadata={
                    "title": title,
                    "url": url,
                    "source": url,
                    "domain": urlparse(url).netloc,
                    "csv_row": int(index) + 2,
                },
            )

            documents.append(document)

        except requests.exceptions.Timeout:
            error_message = "Request timed out."

            print(f"  Failed: {error_message}")

            failed_pages.append(
                {
                    "title": title,
                    "url": url,
                    "error": error_message,
                }
            )

        except requests.exceptions.RequestException as error:
            error_message = f"Request failed: {error}"

            print(f"  Failed: {error_message}")

            failed_pages.append(
                {
                    "title": title,
                    "url": url,
                    "error": error_message,
                }
            )

        except Exception as error:
            error_message = str(error)

            print(f"  Failed: {error_message}")

            failed_pages.append(
                {
                    "title": title,
                    "url": url,
                    "error": error_message,
                }
            )

        # Small delay to avoid sending too many requests at once.
        time.sleep(0.3)

    print()
    print(
        f"Successfully loaded: {len(documents)} pages"
    )
    print(
        f"Failed pages: {len(failed_pages)}"
    )

    if failed_pages:
        failed_dataframe = pd.DataFrame(failed_pages)

        failed_dataframe.to_csv(
            "failed_urls.csv",
            index=False,
        )

        print(
            "Failure details saved to failed_urls.csv"
        )

    return documents


# =========================
# Embedding and search functions
# =========================

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Create the embedding model used for both documents and queries.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


def load_vector_store() -> Chroma:
    """
    Load the existing Chroma vector database.
    """
    if not DATABASE_DIRECTORY.exists():
        raise FileNotFoundError(
            "The Chroma database does not exist. "
            "Run `python ingest.py` first."
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DATABASE_DIRECTORY),
    )


def semantic_search(
    query: str,
    number_of_results: int = 4,
):
    """
    Retrieve the most semantically relevant text chunks.

    Returns a list of:
        (Document, relevance_score)
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The search query cannot be empty."
        )

    if number_of_results < 1:
        raise ValueError(
            "The number of results must be at least 1."
        )

    vector_store = load_vector_store()

    results = (
        vector_store
        .similarity_search_with_relevance_scores(
            query=cleaned_query,
            k=number_of_results,
        )
    )

    return results


def mmr_search(
    query: str,
    number_of_results: int = 4,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
):
    """
    Retrieve chunks using Maximal Marginal Relevance (MMR).

    MMR re-ranks a larger pool of candidates (fetch_k) to balance
    relevance to the query against redundancy between the selected
    chunks, which reduces near-duplicate chunks pulled from the same
    passage. MMR does not produce a comparable relevance score, so the
    score slot in each result pair is None.

    Returns a list of (Document, None).
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The search query cannot be empty."
        )

    if number_of_results < 1:
        raise ValueError(
            "The number of results must be at least 1."
        )

    vector_store = load_vector_store()

    documents = vector_store.max_marginal_relevance_search(
        query=cleaned_query,
        k=number_of_results,
        fetch_k=fetch_k,
        lambda_mult=lambda_mult,
    )

    return [(document, None) for document in documents]


MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You generate alternate phrasings of a search query to "
            "improve document retrieval over international human-rights "
            "documents. Given a question, produce {num_variants} "
            "different reworded versions of it that preserve its "
            "meaning but vary vocabulary, phrasing, and specificity. "
            "Return ONLY the reworded questions, one per line, with no "
            "numbering, bullets, or extra commentary.",
        ),
        ("human", "{question}"),
    ]
)


def generate_query_variants(
    query: str,
    llm,
    num_variants: int = 3,
) -> List[str]:
    """
    Ask an LLM for alternate phrasings of a query, for multi-query retrieval.
    """
    chain = MULTI_QUERY_PROMPT | llm | StrOutputParser()

    raw_output = chain.invoke(
        {
            "question": query,
            "num_variants": num_variants,
        }
    )

    variants = [
        line.strip("-*\t ")
        for line in raw_output.splitlines()
        if line.strip()
    ]

    return variants[:num_variants]


def multi_query_search(
    query: str,
    llm,
    number_of_results: int = 4,
    num_variants: int = 3,
):
    """
    Retrieve chunks using multi-query retrieval.

    Asks an LLM to reword the question a few different ways, runs
    similarity search for the original question and every variant, and
    merges the results by chunk_id (keeping the best score seen for
    each chunk). This improves recall when the original phrasing
    doesn't closely match the vocabulary used in the source documents.

    Returns a list of (Document, relevance_score), best score first.
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The search query cannot be empty."
        )

    if number_of_results < 1:
        raise ValueError(
            "The number of results must be at least 1."
        )

    variants = generate_query_variants(
        cleaned_query,
        llm=llm,
        num_variants=num_variants,
    )

    queries = [cleaned_query] + variants

    vector_store = load_vector_store()

    best_by_chunk = {}

    for variant_query in queries:
        results = vector_store.similarity_search_with_relevance_scores(
            query=variant_query,
            k=number_of_results,
        )

        for document, score in results:
            chunk_id = document.metadata.get("chunk_id")
            key = chunk_id if chunk_id is not None else document.page_content

            if key not in best_by_chunk or score > best_by_chunk[key][1]:
                best_by_chunk[key] = (document, score)

    merged = sorted(
        best_by_chunk.values(),
        key=lambda item: item[1],
        reverse=True,
    )

    return merged[:number_of_results]


RETRIEVAL_METHODS = {
    "similarity": (
        "Baseline similarity search - top-k nearest chunks by cosine "
        "similarity to the query."
    ),
    "mmr": (
        "Maximal Marginal Relevance - re-ranks a larger candidate pool "
        "for diversity, reducing near-duplicate chunks pulled from the "
        "same passage."
    ),
    "multi_query": (
        "Multi-query retrieval - an LLM rewords the question a few "
        "different ways, searches for each, and merges the results to "
        "improve recall when the question's wording doesn't closely "
        "match the source documents."
    ),
}