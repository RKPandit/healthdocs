import logging

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.config import get_settings
from app.services.embedder import get_embedding_model

logger = logging.getLogger(__name__)

_vector_store: FAISS | None = None


def get_vector_store() -> FAISS | None:
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    settings = get_settings()
    index_path = settings.vectordb_dir / "index.faiss"
    if index_path.exists():
        logger.info("Loading existing FAISS index from %s", settings.vectordb_dir)
        _vector_store = FAISS.load_local(
            str(settings.vectordb_dir),
            get_embedding_model(),
            allow_dangerous_deserialization=True,
        )
    return _vector_store


def add_documents(documents: list[Document]) -> int:
    global _vector_store
    settings = get_settings()
    embeddings = get_embedding_model()

    if _vector_store is None:
        # Try loading from disk first
        get_vector_store()

    if _vector_store is None:
        logger.info("Creating new FAISS index with %d documents", len(documents))
        _vector_store = FAISS.from_documents(documents, embeddings)
    else:
        logger.info("Adding %d documents to existing FAISS index", len(documents))
        _vector_store.add_documents(documents)

    settings.vectordb_dir.mkdir(parents=True, exist_ok=True)
    _vector_store.save_local(str(settings.vectordb_dir))
    logger.info("FAISS index saved to %s", settings.vectordb_dir)
    return len(documents)


def get_document_count() -> int:
    store = get_vector_store()
    if store is None:
        return 0
    return store.index.ntotal


def reset_store() -> None:
    """Reset the in-memory store. Used for testing."""
    global _vector_store
    _vector_store = None
