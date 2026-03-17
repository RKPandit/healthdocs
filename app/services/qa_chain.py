import logging
from typing import Any

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.core.config import LLMProvider, get_settings
from app.services.retriever import get_retriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful healthcare document assistant. Answer the user's question "
    "based ONLY on the provided context from healthcare documents. "
    "If the context does not contain enough information to answer, say so clearly. "
    "Do not make up information.\n\n"
    "Context:\n{context}"
)


def _get_llm() -> BaseChatModel:
    settings = get_settings()

    if settings.llm_provider == LLMProvider.OPENAI:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        temperature=0,
    )


def ask_question(question: str) -> dict[str, Any]:
    logger.info("Processing question: %s", question[:100])

    llm = _get_llm()
    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    chain = create_retrieval_chain(retriever, combine_docs_chain)

    result = chain.invoke({"input": question})

    return {
        "answer": result["answer"],
        "source_documents": result.get("context", []),
    }
