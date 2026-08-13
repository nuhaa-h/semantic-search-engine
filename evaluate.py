from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_core.prompts import ChatPromptTemplate

from rag import create_llm, generate_answer
from search_engine import RETRIEVAL_METHODS


# =========================
# Configuration
# =========================

GOLDEN_SET_PATH = Path("eval/golden_set_small.json")
RESULTS_PATH = Path("eval/results.json")

# Reduced from 4 to keep per-call token cost down and finish the
# 3-method comparison within Groq's free-tier daily token cap; see
# eval/results_full_attempt_partial.json for the (incomplete) run at
# the app's real default of 4.
NUMBER_OF_RESULTS = 2

# Judging runs on a separate, smaller model from the one that
# generates answers. Groq tracks rate/token-per-day limits per model,
# so this keeps evaluation from competing with the app's own
# generation quota (llama-3.3-70b-versatile) - structured
# true/false/1-5 classification doesn't need the biggest model.
JUDGE_MODEL = "llama-3.1-8b-instant"

# How much of each retrieved chunk's text to show the judge. Judging
# relevance/faithfulness rarely needs the full ~1000-character chunk,
# and trimming this is one of the cheapest ways to cut token usage
# against Groq's free-tier daily token cap.
JUDGE_CHUNK_CHAR_LIMIT = 400


# Safety cap so a misbehaving/very slow quota can't wedge the process
# forever - after this many consecutive rate-limit retries on the same
# item, give up for this run (progress already made is still saved).
MAX_CONSECUTIVE_RATE_LIMIT_RETRIES = 30

# Extra buffer added on top of Groq's own suggested wait time, since
# the observed quota is a slow continuous trickle-refill rather than a
# clean reset, so retrying at the exact suggested moment often still
# fails by a small margin.
RETRY_BUFFER_SECONDS = 15


class RateLimitError(Exception):
    """Raised when the LLM provider reports a rate/quota limit."""


def _parse_retry_wait_seconds(error_message: str) -> float:
    """
    Parse Groq's "Please try again in 1m39.36s" hint out of a 429
    error message. Falls back to 60s if the message doesn't match.
    """
    match = re.search(
        r"try again in (?:(\d+)m)?([\d.]+)s", error_message
    )

    if not match:
        return 60.0

    minutes = float(match.group(1)) if match.group(1) else 0.0
    seconds = float(match.group(2))

    return minutes * 60 + seconds


# =========================
# LLM-judge prompt
# =========================
#
# All three metrics (faithfulness, context precision, answer relevance)
# are scored in a single call instead of three separate ones - this is
# the main lever for cutting token usage, since it collapses 3 LLM
# round-trips (each re-sending the question/context/answer) into 1.

EVAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are evaluating one turn of a RAG system on three "
            "independent dimensions. Respond with ONLY valid JSON in "
            "exactly this shape, no other text:\n"
            '{{\n'
            '  "claims": [{{"claim": "...", "supported": true}}],\n'
            '  "chunk_relevance": [true, false],\n'
            '  "answer_relevance_score": 5\n'
            "}}\n\n"
            "1. claims: break the ANSWER into its individual factual "
            "claims. For each, set \"supported\": true only if it is "
            "directly supported by the CONTEXT below, false otherwise. "
            "If the answer makes no factual claims about the subject "
            "(e.g. it correctly says the context doesn't contain the "
            "answer), return an empty list.\n"
            "2. chunk_relevance: for each numbered chunk in CONTEXT, "
            "in order, true if it is relevant to answering the "
            "QUESTION (even partially), false otherwise. Must have "
            "exactly one boolean per chunk.\n"
            "3. answer_relevance_score: integer 1-5 for whether the "
            "ANSWER addresses the QUESTION that was asked, regardless "
            "of whether it is correct or grounded. A response that "
            "correctly explains the information isn't available in "
            "the documents scores 5 - that IS the correct response "
            "when information is missing. A response that ignores or "
            "answers a different question scores low.",
        ),
        (
            "human",
            "QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
            "ANSWER:\n{answer}",
        ),
    ]
)


def _parse_json(raw: str) -> dict:
    """
    Extract and parse a JSON object from an LLM response, tolerating
    stray text/markdown fences around it.
    """
    raw = raw.strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)

    if match:
        raw = match.group(0)

    return json.loads(raw)


def _is_rate_limit_error(error: Exception) -> bool:
    message = str(error).lower()
    return "429" in message or "rate_limit" in message or "rate limit" in message


# =========================
# Scoring
# =========================

def format_context_for_generation(results) -> str:
    return "\n\n".join(
        document.page_content for document, _score in results
    )


def format_chunks_for_judge(results) -> str:
    return "\n\n".join(
        f"[{index + 1}] {document.page_content[:JUDGE_CHUNK_CHAR_LIMIT]}"
        for index, (document, _score) in enumerate(results)
    )


def score_all(
    question: str,
    answer: str,
    results,
    llm,
) -> Tuple[float, float, float]:
    """
    Score faithfulness, context precision, and answer relevance in a
    single LLM call. Returns (faithfulness, context_precision,
    answer_relevance), each normalized to 0-1.
    """
    chunks_text = format_chunks_for_judge(results) if results else ""

    chain = EVAL_PROMPT | llm

    response = chain.invoke(
        {
            "question": question,
            "context": chunks_text or "(no chunks retrieved)",
            "answer": answer,
        }
    )

    try:
        data = _parse_json(response.content)

    except (json.JSONDecodeError, AttributeError):
        # The judge occasionally returns malformed JSON (e.g. an
        # unescaped quote inside a claim string). Fall back to
        # neutral scores rather than losing the whole item.
        return 0.5, 0.5, 0.5

    claims = data.get("claims", [])

    if claims:
        supported = sum(1 for claim in claims if claim.get("supported"))
        faithfulness = supported / len(claims)
    else:
        faithfulness = 1.0

    chunk_relevance = data.get("chunk_relevance", [])

    if results and chunk_relevance:
        context_precision = (
            sum(1 for is_relevant in chunk_relevance if is_relevant)
            / len(chunk_relevance)
        )
    else:
        context_precision = 0.0

    raw_score = int(data.get("answer_relevance_score", 3))
    raw_score = max(1, min(5, raw_score))
    answer_relevance = (raw_score - 1) / 4

    return faithfulness, context_precision, answer_relevance


# =========================
# Harness
# =========================

def run_item(item: dict, method: str, generation_llm, judge_llm) -> dict:
    """
    Run one golden-set item through one retrieval method and score it.
    """
    chat_history: List[Dict[str, str]] = []

    if item["setup_question"]:
        setup_result = generate_answer(
            query=item["setup_question"],
            chat_history=[],
            number_of_results=NUMBER_OF_RESULTS,
            retrieval_method=method,
        )

        chat_history = [
            {"role": "user", "content": item["setup_question"]},
            {"role": "assistant", "content": setup_result["answer"]},
        ]

    result = generate_answer(
        query=item["question"],
        chat_history=chat_history,
        number_of_results=NUMBER_OF_RESULTS,
        retrieval_method=method,
    )

    faithfulness, context_precision, answer_relevance = score_all(
        item["question"],
        result["answer"],
        result["sources"],
        judge_llm,
    )

    return {
        "id": item["id"],
        "category": item["category"],
        "method": method,
        "question": item["question"],
        "standalone_question": result["standalone_question"],
        "answer": result["answer"],
        "faithfulness": faithfulness,
        "context_precision": context_precision,
        "answer_relevance": answer_relevance,
    }


def summarize(records: List[dict]) -> None:
    if not records:
        print("No records to summarize.")
        return

    print()
    print("=" * 88)
    print("OVERALL RESULTS BY RETRIEVAL METHOD")
    print("=" * 88)
    print(
        f"{'Method':<14}{'Faithfulness':>14}{'Context Prec.':>16}"
        f"{'Answer Relev.':>16}{'n':>6}"
    )

    for method in RETRIEVAL_METHODS:
        method_records = [r for r in records if r["method"] == method]

        if not method_records:
            print(f"{method:<14}{'(no data yet)':>52}")
            continue

        faithfulness = statistics.mean(
            r["faithfulness"] for r in method_records
        )
        context_precision = statistics.mean(
            r["context_precision"] for r in method_records
        )
        answer_relevance = statistics.mean(
            r["answer_relevance"] for r in method_records
        )

        print(
            f"{method:<14}{faithfulness:>14.3f}{context_precision:>16.3f}"
            f"{answer_relevance:>16.3f}{len(method_records):>6}"
        )

    categories = sorted({r["category"] for r in records})

    for category in categories:
        print()
        print("-" * 88)
        print(f"CATEGORY: {category}")
        print("-" * 88)
        print(
            f"{'Method':<14}{'Faithfulness':>14}{'Context Prec.':>16}"
            f"{'Answer Relev.':>16}{'n':>6}"
        )

        for method in RETRIEVAL_METHODS:
            method_records = [
                r
                for r in records
                if r["method"] == method and r["category"] == category
            ]

            if not method_records:
                continue

            faithfulness = statistics.mean(
                r["faithfulness"] for r in method_records
            )
            context_precision = statistics.mean(
                r["context_precision"] for r in method_records
            )
            answer_relevance = statistics.mean(
                r["answer_relevance"] for r in method_records
            )

            print(
                f"{method:<14}{faithfulness:>14.3f}"
                f"{context_precision:>16.3f}{answer_relevance:>16.3f}"
                f"{len(method_records):>6}"
            )


def load_existing_records() -> List[dict]:
    if not RESULTS_PATH.exists():
        return []

    try:
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    except json.JSONDecodeError:
        return []


def main() -> None:
    golden_set = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))

    generation_llm = create_llm()
    judge_llm = create_llm(model=JUDGE_MODEL)

    records: List[dict] = load_existing_records()

    already_done = {(r["id"], r["method"]) for r in records}

    pending = [
        (method, item)
        for method in RETRIEVAL_METHODS
        for item in golden_set
        if (item["id"], method) not in already_done
    ]

    total_runs = len(golden_set) * len(RETRIEVAL_METHODS)

    print(
        f"{len(already_done)}/{total_runs} runs already completed "
        f"(resuming). {len(pending)} remaining."
    )

    stopped_early = False

    for run_number, (method, item) in enumerate(pending, start=1):
        print(
            f"[{run_number}/{len(pending)}] method={method} "
            f"id={item['id']} ({item['category']})"
        )

        for attempt in range(1, MAX_CONSECUTIVE_RATE_LIMIT_RETRIES + 1):
            try:
                record = run_item(item, method, generation_llm, judge_llm)
                records.append(record)

                RESULTS_PATH.write_text(
                    json.dumps(records, indent=2),
                    encoding="utf-8",
                )
                break

            except Exception as error:
                print(f"  Failed: {error}")

                if not _is_rate_limit_error(error):
                    break

                if attempt == MAX_CONSECUTIVE_RATE_LIMIT_RETRIES:
                    print(
                        "\nStopping early: rate limit persisted after "
                        f"{MAX_CONSECUTIVE_RATE_LIMIT_RETRIES} retries. "
                        "Progress so far is saved. Re-run `python "
                        "evaluate.py` later to resume from here."
                    )
                    stopped_early = True
                    break

                wait_seconds = (
                    _parse_retry_wait_seconds(str(error))
                    + RETRY_BUFFER_SECONDS
                )

                print(
                    f"  Rate limited, waiting {wait_seconds:.0f}s "
                    f"before retry (attempt {attempt}/"
                    f"{MAX_CONSECUTIVE_RATE_LIMIT_RETRIES})..."
                )

                time.sleep(wait_seconds)

        if stopped_early:
            break

    summarize(records)

    print()
    print(f"Results saved to {RESULTS_PATH.resolve()}")

    if stopped_early:
        remaining = total_runs - len(
            {(r["id"], r["method"]) for r in records}
        )
        print(f"{remaining} runs still remaining - re-run to continue.")


if __name__ == "__main__":
    main()
