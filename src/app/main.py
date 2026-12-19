from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api.routes import router as api_router
from app.core.rag_bot import RAGBot


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_bot = RAGBot()
    yield


app = FastAPI(
    title="LocalBrain API",
    description="Локальный RAG-ассистент на базе Ollama + ChromaDB",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(api_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
