from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import get_settings
from app.services.vector_store import get_vector_store


def get_retriever() -> VectorStoreRetriever:
    store = get_vector_store()
    if store is None:
        raise RuntimeError("No documents indexed yet. Upload documents first.")

    settings = get_settings()
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.retrieval_top_k},
    )
