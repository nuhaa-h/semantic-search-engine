from __future__ import annotations

import streamlit as st

from rag import generate_answer
from search_engine import semantic_search


st.set_page_config(
    page_title="Human Rights Semantic Search",
    page_icon="🔎",
    layout="wide",
)

st.title("Human Rights Semantic Search")

st.write(
    "Search human-rights conventions, declarations, protocols, "
    "statutes, and international legal documents by meaning."
)

mode = st.radio(
    "Mode",
    options=["Generated answer (RAG)", "Raw chunks (semantic search)"],
    horizontal=True,
)

query = st.text_input(
    "Ask a question or search the collection",
    placeholder=(
        "Example: What protections exist against "
        "discrimination toward women?"
    ),
)

number_of_results = st.slider(
    "Number of source chunks to retrieve",
    min_value=1,
    max_value=10,
    value=4,
)


def render_sources(results) -> None:
    for rank, (document, score) in enumerate(results, start=1):
        metadata = document.metadata

        title = metadata.get("title", "Untitled document")
        url = metadata.get("url", "")
        chunk_id = metadata.get("chunk_id", "Unknown")

        with st.container(border=True):
            st.subheader(f"{rank}. {title}")

            columns = st.columns(2)

            columns[0].metric("Relevance score", f"{score:.3f}")
            columns[1].write(f"**Chunk:** {chunk_id}")

            st.write(document.page_content)

            if url:
                st.link_button("Open original document", url)


if st.button("Search", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Enter a search query first.")

    elif mode == "Generated answer (RAG)":
        try:
            with st.spinner(
                "Retrieving context and generating an answer..."
            ):
                result = generate_answer(
                    query=query,
                    number_of_results=number_of_results,
                )

            st.subheader("Answer")
            st.write(result["answer"])

            if result["sources"]:
                st.divider()
                st.subheader(
                    f"Sources ({len(result['sources'])} chunks used)"
                )
                render_sources(result["sources"])

        except FileNotFoundError as error:
            st.error(str(error))
            st.info(
                "Run `python ingest.py` before launching the app."
            )

        except ValueError as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"Answer generation failed: {error}")

    else:
        try:
            with st.spinner("Searching the documents..."):
                results = semantic_search(
                    query=query,
                    number_of_results=number_of_results,
                )

            if not results:
                st.info("No results were found.")

            else:
                st.success(
                    f"Retrieved {len(results)} relevant chunks."
                )
                render_sources(results)

        except FileNotFoundError as error:
            st.error(str(error))
            st.info(
                "Run `python ingest.py` before launching the app."
            )

        except Exception as error:
            st.error(f"Search failed: {error}")
