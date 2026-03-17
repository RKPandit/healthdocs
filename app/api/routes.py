import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app import __version__
from app.api.dependencies import get_app_settings
from app.core.config import Settings
from app.models.schemas import AskRequest, AskResponse, HealthResponse, SourceChunk, UploadResponse
from app.services.chunker import chunk_document
from app.services.parser import SUPPORTED_EXTENSIONS, parse_document
from app.services.qa_chain import ask_question
from app.services.vector_store import add_documents, get_document_count

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_app_settings)):
    return HealthResponse(
        status="ok",
        version=__version__,
        llm_provider=settings.llm_provider.value,
        llm_model=settings.llm_model,
        documents_indexed=get_document_count(),
    )


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload(file: UploadFile, settings: Settings = Depends(get_app_settings)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    doc_id = uuid.uuid4().hex
    save_path = settings.raw_dir / f"{doc_id}{suffix}"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    content = await file.read()
    save_path.write_bytes(content)
    logger.info("Saved uploaded file to %s", save_path)

    parsed = parse_document(save_path)
    chunks = chunk_document(parsed)

    if not chunks:
        raise HTTPException(status_code=400, detail="No text content found in the document.")

    add_documents(chunks)

    return UploadResponse(
        filename=file.filename,
        document_id=doc_id,
        num_chunks=len(chunks),
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = ask_question(request.question)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    sources = []
    for doc in result["source_documents"]:
        sources.append(
            SourceChunk(
                content=doc.page_content,
                document_name=doc.metadata.get("source", "unknown"),
                page_number=doc.metadata.get("page"),
                chunk_index=doc.metadata.get("chunk_index"),
            )
        )

    return AskResponse(answer=result["answer"], sources=sources)
