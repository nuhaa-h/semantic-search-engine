from __future__ import annotations

import streamlit as st

from rag import generate_answer
from search_engine import RETRIEVAL_METHODS, semantic_search


st.set_page_config(
    page_title="Human Rights Semantic Search",
    page_icon="🔎",
    layout="wide",
)

st.title("Human Rights Semantic Search")

st.write(
    "Chat about human-rights conventions, declarations, protocols, "
    "statutes, and international legal documents, or search the "
    "collection directly by meaning."
)

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


def render_sources(results) -> None:
    for rank, (document, score) in enumerate(results, start=1):
        metadata = document.metadata

        title = metadata.get("title", "Untitled document")
        url = metadata.get("url", "")
        chunk_id = metadata.get("chunk_id", "Unknown")

        with st.container(border=True):
            st.subheader(f"{rank}. {title}")

            columns = st.columns(2)

            score_text = f"{score:.3f}" if score is not None else "N/A"
            columns[0].metric("Relevance score", score_text)
            columns[1].write(f"**Chunk:** {chunk_id}")

            st.write(document.page_content)

            if url:
                st.link_button("Open original document", url)


with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Mode",
        options=["Chat (RAG)", "Raw chunks (semantic search)"],
        help=(
            "Chat mode remembers earlier turns and generates an "
            "answer. Raw chunks mode is a single-shot search with no "
            "memory or generation."
        ),
    )

    number_of_results = st.slider(
        "Number of source chunks to retrieve",
        min_value=1,
        max_value=10,
        value=4,
    )

    retrieval_method = "similarity"

    if mode == "Chat (RAG)":
        method_options = list(RETRIEVAL_METHODS.keys())

        retrieval_method = st.selectbox(
            "Retrieval method",
            options=method_options,
            index=method_options.index("mmr"),
            format_func=lambda key: key.replace("_", " ").title(),
            help="\n\n".join(
                f"**{name.replace('_', ' ').title()}:** {description}"
                for name, description in RETRIEVAL_METHODS.items()
            ),
        )

        st.caption(RETRIEVAL_METHODS[retrieval_method])

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()


if mode == "Chat (RAG)":
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

            sources = message.get("sources")

            if sources:
                with st.expander(f"Sources ({len(sources)} chunks used)"):
                    render_sources(sources)

    user_input = st.chat_input(
        "Ask a question, or a follow-up (e.g. 'What about its "
        "enforcement?')"
    )

    if user_input:
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input}
        )

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            try:
                with st.spinner(
                    "Retrieving context and generating an answer..."
                ):
                    history_so_far = st.session_state.chat_messages[:-1]

                    result = generate_answer(
                        query=user_input,
                        chat_history=history_so_far,
                        number_of_results=number_of_results,
                        retrieval_method=retrieval_method,
                    )

                st.write(result["answer"])

                if (
                    result["standalone_question"].strip()
                    != user_input.strip()
                ):
                    st.caption(
                        "Searched as: "
                        f"“{result['standalone_question']}”"
                    )

                if result["sources"]:
                    with st.expander(
                        f"Sources ({len(result['sources'])} chunks used)"
                    ):
                        render_sources(result["sources"])

                st.session_state.chat_messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )

            except FileNotFoundError as error:
                st.error(str(error))
                st.info("Run `python ingest.py` before launching the app.")

            except ValueError as error:
                st.error(str(error))

            except Exception as error:
                st.error(f"Answer generation failed: {error}")

else:
    query = st.text_input(
        "Search the collection",
        placeholder=(
            "Example: What protections exist against "
            "discrimination toward women?"
        ),
    )

    if st.button("Search", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Enter a search query first.")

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
                    st.success(f"Retrieved {len(results)} relevant chunks.")
                    render_sources(results)

            except FileNotFoundError as error:
                st.error(str(error))
                st.info("Run `python ingest.py` before launching the app.")

            except Exception as error:
                st.error(f"Search failed: {error}")
