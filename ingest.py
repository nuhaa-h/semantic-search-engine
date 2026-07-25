from __future__ import annotations

import os
import shutil
import stat
import time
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


def _clear_readonly_and_retry(func, path, _exc_info) -> None:
    """
    shutil.rmtree onerror handler for Windows.

    Sync clients such as OneDrive can leave behind read-only cloud
    placeholder entries that plain rmtree can never delete, regardless
    of retries. Clearing the read-only attribute before retrying the
    failed operation resolves this.
    """
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _remove_directory_with_retries(
    directory: Path,
    attempts: int = 5,
    delay_seconds: float = 2.0,
) -> None:
    """
    Remove a directory tree, retrying on transient Windows file locks.

    On Windows, sync clients such as OneDrive can briefly hold a file
    handle open right after it is written, causing shutil.rmtree to
    fail with PermissionError even though nothing is really using the
    file anymore. Retrying with a short delay resolves this in almost
    all cases; clearing read-only attributes (see
    _clear_readonly_and_retry) handles the rest.
    """
    last_error: PermissionError | None = None

    for attempt in range(1, attempts + 1):
        try:
            shutil.rmtree(directory, onerror=_clear_readonly_and_retry)
            return

        except PermissionError as error:
            last_error = error

            if attempt < attempts:
                print(
                    f"  Directory is locked, retrying in "
                    f"{delay_seconds:.0f}s "
                    f"(attempt {attempt}/{attempts})..."
                )
                time.sleep(delay_seconds)

    raise PermissionError(
        "Could not remove the existing chroma_db directory because a "
        "file inside it is still open by another process. This is "
        "commonly a running `streamlit run app.py`, or (if this "
        "project lives inside a OneDrive-synced folder) OneDrive "
        "briefly locking a file while syncing. Stop that process, or "
        "pause OneDrive syncing, then re-run `python ingest.py`."
    ) from last_error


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
        _remove_directory_with_retries(DATABASE_DIRECTORY)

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