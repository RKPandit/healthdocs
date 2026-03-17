from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)

    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    settings.vectordb_dir.mkdir(parents=True, exist_ok=True)

    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="HealthDocs Q&A",
        description="RAG-based healthcare document Q&A assistant",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
