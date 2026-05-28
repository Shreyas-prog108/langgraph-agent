"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.memory import router as memory_router
from app.config import get_settings
from app.db.database import init_db
from app.schemas.responses import HealthResponse
from app.utils.logging import setup_logging

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
STATIC_DIR = ROOT_DIR / "app" / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        description="Intelligent chatbot with advanced memory management",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(memory_router)

    if FRONTEND_DIR.exists():
        app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health", response_model=HealthResponse)
    def health(current_settings=Depends(get_settings)) -> HealthResponse:
        return HealthResponse(
            status="healthy",
            version=current_settings.app_version,
            llm_mode="stub" if current_settings.use_stub_llm else "live",
            database="connected",
        )

    @app.get("/")
    def dashboard():
        index = FRONTEND_DIR / "index.html"
        if index.exists():
            return FileResponse(index)
        index = STATIC_DIR / "index.html"
        if index.exists():
            return FileResponse(index)
        return {"message": "Memory Chatbot API", "docs": "/docs"}

    return app


app = create_app()
