from __future__ import annotations

import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from search_engine import load_human_rights_documents


DATABASE_DIRECTORY = Path("chroma_db")
COLLECTION_NAME = "human_rights_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def create_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


def build_vector_database() -> None:
    print("Downloading and loading webpages...")

    documents = load_human_rights_documents()

    if not documents:
        raise ValueError(
            "No webpages were loaded successfully."
        )

    print(f"Loaded {len(documents)} complete webpages.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)

    chunks = [
        chunk
        for chunk in chunks
        if len(chunk.page_content.strip()) >= 50
    ]

    if not chunks:
        raise ValueError("No usable chunks were created.")

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    print(f"Created {len(chunks)} chunks.")

    if DATABASE_DIRECTORY.exists():
        print("Removing the previous vector database...")
        shutil.rmtree(DATABASE_DIRECTORY)

    print("Loading the embedding model...")

    embeddings = create_embeddings()

    print("Creating the Chroma vector database...")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(DATABASE_DIRECTORY),
    )

    print()
    print("Ingestion completed successfully.")
    print(f"Webpages: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Database: {DATABASE_DIRECTORY.resolve()}")


if __name__ == "__main__":
    try:
        build_vector_database()

    except KeyboardInterrupt:
        print("\nIngestion cancelled.")

    except Exception as error:
        print(f"\nIngestion failed: {error}")
        raise