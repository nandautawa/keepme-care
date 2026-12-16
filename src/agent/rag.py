"""ChromaDB-backed retriever over TelcoMax plan terms and ToS PDFs."""
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _get_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def get_retriever():
    """Return a ChromaDB retriever. Uses pre-built index if available."""
    from langchain_chroma import Chroma

    persist_dir = os.environ.get("VECTORSTORE_PATH", "data/vectorstore")
    embeddings = _get_embeddings()

    # Try existing index first
    try:
        vs = Chroma(
            collection_name="plan_terms",
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        if vs._collection.count() > 0:
            return vs.as_retriever(search_kwargs={"k": 3})
    except Exception:
        pass

    # Build index from PDFs
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    docs_path = Path(os.environ.get("DOCS_PATH", "data/docs/pdfs"))
    if not docs_path.exists():
        raise RuntimeError(
            f"PDF directory not found: {docs_path}. "
            "Run the data pipeline first: python scripts/setup.py"
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    all_docs = []
    for pdf_file in sorted(docs_path.glob("*.pdf")):
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()
        chunks = splitter.split_documents(pages)
        for chunk in chunks:
            chunk.metadata["source_file"] = pdf_file.name
        all_docs.extend(chunks)

    if not all_docs:
        raise RuntimeError(
            f"No PDFs found in {docs_path}. "
            "Run the data pipeline first: python scripts/setup.py"
        )

    vs = Chroma.from_documents(
        all_docs,
        embeddings,
        collection_name="plan_terms",
        persist_directory=persist_dir,
    )
    return vs.as_retriever(search_kwargs={"k": 3})


def retrieve(query: str) -> str:
    """Semantic search over plan terms PDFs. Returns chunks with source citations."""
    retriever = get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant plan terms found for that query."
    parts = []
    for doc in docs:
        src = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[Source: {src}, page {page}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)
