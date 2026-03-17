from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    filename: str
    document_id: str
    num_chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class SourceChunk(BaseModel):
    content: str
    document_name: str
    page_number: int | None = None
    chunk_index: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    llm_model: str
    documents_indexed: int
