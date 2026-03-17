from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class LLMProvider(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    # LLM
    llm_provider: LLMProvider = LLMProvider.OPENAI
    llm_model: str = "gpt-4o"
    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval
    retrieval_top_k: int = 4

    # Paths
    data_dir: Path = Path("data")

    # Logging
    log_level: str = "INFO"

    @property
    def llm_api_key(self) -> str:
        if self.llm_provider == LLMProvider.OPENAI:
            return self.openai_api_key
        return self.anthropic_api_key

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def vectordb_dir(self) -> Path:
        return self.data_dir / "vectordb"


@lru_cache
def get_settings() -> Settings:
    return Settings()
