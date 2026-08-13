from __future__ import annotations

import os
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from search_engine import mmr_search, multi_query_search, semantic_search


# =========================
# Project configuration
# =========================

load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"

# Number of most-recent chat messages (user + assistant turns combined)
# kept for question condensing and answer generation. Bounds token
# usage/latency in long conversations.
MAX_HISTORY_MESSAGES = 6

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about "
    "international human-rights documents. Answer the question using "
    "ONLY the context provided below - do not use outside knowledge. "
    "Each context entry is tagged with the title of its source "
    "document; refer to those titles when relevant. "
    "If the context does not contain enough information to answer the "
    "question, say clearly that you don't know based on the provided "
    "documents instead of guessing. "
    "The conversation history is provided so you can keep your answer "
    "coherent with earlier turns (e.g. resolve 'it' or 'that "
    "convention'), but the substance of your answer must still come "
    "only from the context below."
)

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

CONDENSE_SYSTEM_PROMPT = (
    "Given a conversation history and a follow-up question, rewrite the "
    "follow-up question as a standalone question that can be "
    "understood without reading the conversation history. Resolve "
    "pronouns and implicit references (e.g. 'it', 'that treaty', 'the "
    "second one') using the history. Preserve the original intent - do "
    "not answer the question, and do not add information the user "
    "didn't ask for. If the follow-up question is already standalone, "
    "return it unchanged. Return ONLY the rewritten question, with no "
    "extra commentary or quotation marks."
)

CONDENSE_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", CONDENSE_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "Follow-up question: {question}"),
    ]
)

RETRIEVAL_FUNCTIONS = {
    "similarity": (
        lambda query, llm, k: semantic_search(
            query=query, number_of_results=k
        )
    ),
    "mmr": (
        lambda query, llm, k: mmr_search(
            query=query, number_of_results=k
        )
    ),
    "multi_query": (
        lambda query, llm, k: multi_query_search(
            query=query, llm=llm, number_of_results=k
        )
    ),
}


# =========================
# LLM and RAG functions
# =========================

def create_llm(model: str = GROQ_MODEL) -> ChatGroq:
    """
    Create a Groq chat model. Defaults to the model used to generate
    answers, but callers (e.g. evaluate.py's LLM judge) can pass a
    different model - useful since Groq tracks rate/token limits
    per-model, so scoring with a separate smaller model doesn't
    compete with the app's own generation quota.
    """
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to a .env file in the "
            "project root (see .env.example)."
        )

    return ChatGroq(
        model=model,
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


def _to_langchain_messages(
    chat_history: List[Dict[str, str]],
) -> List[HumanMessage | AIMessage]:
    """
    Convert [{"role": "user"|"assistant", "content": ...}, ...] into
    LangChain message objects for use in a MessagesPlaceholder.
    """
    messages: List[HumanMessage | AIMessage] = []

    for turn in chat_history:
        role = turn.get("role")
        content = turn.get("content", "")

        if role == "user":
            messages.append(HumanMessage(content=content))

        elif role == "assistant":
            messages.append(AIMessage(content=content))

    return messages


def condense_question(
    query: str,
    chat_history: List[Dict[str, str]],
    llm: ChatGroq,
) -> str:
    """
    Rewrite a follow-up question as a standalone question.

    Multi-turn follow-ups (e.g. "what about its enforcement?") often
    retrieve poorly on their own, since the embedding model has no way
    to know what "its" refers to. This resolves such references using
    the recent conversation history before retrieval runs, so search
    is done against a self-contained question.

    Returns the query unchanged if there is no history yet.
    """
    if not chat_history:
        return query

    chain = CONDENSE_PROMPT_TEMPLATE | llm

    response = chain.invoke(
        {
            "chat_history": _to_langchain_messages(chat_history),
            "question": query,
        }
    )

    standalone_question = response.content.strip()

    return standalone_question or query


def generate_answer(
    query: str,
    chat_history: List[Dict[str, str]] | None = None,
    number_of_results: int = 4,
    retrieval_method: str = "mmr",
):
    """
    Answer a question using retrieval-augmented generation, with
    conversational memory.

    `chat_history` is the prior turns of the conversation, as
    [{"role": "user"|"assistant", "content": ...}, ...], oldest first
    (the current `query` should NOT be included in it). It is capped
    to the most recent MAX_HISTORY_MESSAGES messages before use.

    Follow-up questions are first rewritten into a standalone question
    using that history (see condense_question), and retrieval is run
    against the standalone question so it isn't thrown off by pronouns
    or references to earlier turns. The full history is then included
    when generating the final answer, so the response stays coherent
    with the conversation.

    `retrieval_method` selects which retrieval technique to use -
    "similarity" (baseline), "mmr", or "multi_query" (see
    search_engine.RETRIEVAL_METHODS).

    Returns a dict with:
        "answer": the generated answer text
        "sources": the (Document, relevance_score) pairs used as context
        "standalone_question": the question actually used for retrieval
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("The question cannot be empty.")

    if retrieval_method not in RETRIEVAL_FUNCTIONS:
        raise ValueError(
            f"Unknown retrieval_method: {retrieval_method!r}. "
            f"Choose one of: {sorted(RETRIEVAL_FUNCTIONS)}"
        )

    capped_history = (chat_history or [])[-MAX_HISTORY_MESSAGES:]

    llm = create_llm()

    standalone_question = condense_question(
        cleaned_query,
        capped_history,
        llm,
    )

    retrieve = RETRIEVAL_FUNCTIONS[retrieval_method]
    results = retrieve(standalone_question, llm, number_of_results)

    if not results:
        return {
            "answer": (
                "I don't know based on the provided documents - no "
                "relevant chunks were found."
            ),
            "sources": [],
            "standalone_question": standalone_question,
        }

    context = format_context(results)

    chain = PROMPT_TEMPLATE | llm

    response = chain.invoke(
        {
            "chat_history": _to_langchain_messages(capped_history),
            "context": context,
            "question": cleaned_query,
        }
    )

    return {
        "answer": response.content,
        "sources": results,
        "standalone_question": standalone_question,
    }
