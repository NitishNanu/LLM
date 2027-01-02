import hashlib
from pathlib import Path

import pymupdf
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Put all your PDFs in the "docs" folder next to this file
DOCS_DIR = Path(__file__).parent / "docs"
# The index is saved here, so PDFs are embedded only once
DB_DIR = Path(__file__).parent / "chroma_db"


def build_store(embeddings):
    store = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    saved = set(store.get(include=[])["ids"])
    current = set()

    files = sorted(DOCS_DIR.glob("*.pdf"))
    for count, path in enumerate(files, start=1):
        print(f"Reading {count}/{len(files)}: {path.name}", flush=True)
        texts, metadatas, ids = [], [], []
        try:
            with pymupdf.open(path) as pdf:
                for number, page in enumerate(pdf, start=1):
                    for chunk in splitter.split_text(page.get_text()):
                        # Same file, page and text always gives the same ID
                        key = f"{path.name}|{number}|{chunk}"
                        chunk_id = hashlib.md5(key.encode("utf-8", "ignore")).hexdigest()
                        if chunk_id not in ids:
                            ids.append(chunk_id)
                            texts.append(chunk)
                            metadatas.append({"file": path.name, "page": number})
        except Exception as error:
            # One bad PDF should not stop the other files
            print(f"  Skipped: {error}")
            continue

        if not ids:
            print("  No text found (is it scanned?)")
        current.update(ids)

        # Embed only the new chunks, 500 at a time
        new = [i for i, chunk_id in enumerate(ids) if chunk_id not in saved]
        for start in range(0, len(new), 500):
            batch = new[start:start + 500]
            store.add_texts([texts[i] for i in batch],
                            metadatas=[metadatas[i] for i in batch],
                            ids=[ids[i] for i in batch])

    if not current:
        raise SystemExit("No readable PDFs found in the docs folder.")

    # Remove chunks of PDFs you deleted or changed
    old = list(saved - current)
    for start in range(0, len(old), 500):
        store.delete(ids=old[start:start + 500])

    return store


# A small free model that runs on your computer
store = build_store(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))


def retrieve(question):
    # The 4 chunks closest in meaning to the question
    return store.similarity_search(question, k=4)


def label(doc):
    return f"{doc.metadata['file']}, page {doc.metadata['page']}"


def format_context(docs):
    # Number each chunk so the model can point to it
    return "\n\n".join(
        f"[{i}] ({label(doc)})\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )