from __future__ import annotations

from rag import create_llm
from search_engine import RETRIEVAL_METHODS, mmr_search, multi_query_search, semantic_search


SAMPLE_QUERIES = [
    "What protections exist against discrimination toward women?",
    "Rights of a child in armed conflict",
    "Freedom of expression and its limitations",
    "How are refugees protected under international law?",
]

NUMBER_OF_RESULTS = 4


def run_method(method: str, query: str, llm):
    if method == "similarity":
        return semantic_search(query=query, number_of_results=NUMBER_OF_RESULTS)

    if method == "mmr":
        return mmr_search(query=query, number_of_results=NUMBER_OF_RESULTS)

    if method == "multi_query":
        return multi_query_search(
            query=query, llm=llm, number_of_results=NUMBER_OF_RESULTS
        )

    raise ValueError(f"Unknown method: {method}")


def chunk_key(document) -> str:
    chunk_id = document.metadata.get("chunk_id")
    return str(chunk_id) if chunk_id is not None else document.page_content[:50]


def describe_results(results) -> str:
    lines = []

    for rank, (document, score) in enumerate(results, start=1):
        title = document.metadata.get("title", "Untitled document")
        chunk_id = document.metadata.get("chunk_id", "?")
        score_text = f"{score:.3f}" if score is not None else "  N/A"

        lines.append(f"    {rank}. [chunk {chunk_id}] ({score_text}) {title}")

    return "\n".join(lines)


def main() -> None:
    llm = create_llm()

    for query in SAMPLE_QUERIES:
        print("=" * 80)
        print(f"Query: {query}")
        print("=" * 80)

        results_by_method = {}

        for method in RETRIEVAL_METHODS:
            results = run_method(method, query, llm)
            results_by_method[method] = results

            print(f"\n[{method}] {RETRIEVAL_METHODS[method]}")
            print(describe_results(results))

        baseline_keys = {
            chunk_key(document)
            for document, _score in results_by_method["similarity"]
        }

        print("\nOverlap with baseline similarity search:")

        for method in RETRIEVAL_METHODS:
            if method == "similarity":
                continue

            method_keys = {
                chunk_key(document)
                for document, _score in results_by_method[method]
            }

            overlap = len(baseline_keys & method_keys)

            print(
                f"  {method}: {overlap}/{len(baseline_keys)} chunks "
                "shared with baseline"
            )

        print()


if __name__ == "__main__":
    main()
