from __future__ import annotations

import os
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from search_engine import semantic_search


# =========================
# Project configuration
# =========================

load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about "
    "international human-rights documents. Answer the question using "
    "ONLY the context provided below - do not use outside knowledge. "
    "Each context entry is tagged with the title of its source "
    "document; refer to those titles when relevant. "
    "If the context does not contain enough information to answer the "
    "question, say clearly that you don't know based on the provided "
    "documents instead of guessing."
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)


# =========================
# LLM and RAG functions
# =========================

def create_llm() -> ChatGroq:
    """
    Create the Groq chat model used to generate answers.
    """
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to a .env file in the "
            "project root (see .env.example)."
        )

    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0,
    )


def format_context(
    results: List[Tuple[Document, float]],
) -> str:
    """
    Format retrieved chunks into a single context block for the prompt.
    """
    blocks = []

    for rank, (document, _score) in enumerate(results, start=1):
        title = document.metadata.get("title", "Untitled document")

        blocks.append(
            f"[{rank}] Source: {title}\n{document.page_content}"
        )

    return "\n\n".join(blocks)


def generate_answer(
    query: str,
    number_of_results: int = 4,
):
    """
    Answer a question using retrieval-augmented generation.

    Retrieves the most relevant chunks with the Week 1 semantic search
    engine, then asks a Groq-hosted LLM to answer the question using
    only that retrieved context.

    Returns a dict with:
        "answer": the generated answer text
        "sources": the (Document, relevance_score) pairs used as context
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("The question cannot be empty.")

    results = semantic_search(
        query=cleaned_query,
        number_of_results=number_of_results,
    )

    if not results:
        return {
            "answer": (
                "I don't know based on the provided documents - no "
                "relevant chunks were found."
            ),
            "sources": [],
        }

    context = format_context(results)

    llm = create_llm()

    chain = PROMPT_TEMPLATE | llm

    response = chain.invoke(
        {
            "context": context,
            "question": cleaned_query,
        }
    )

    return {
        "answer": response.content,
        "sources": results,
    }
