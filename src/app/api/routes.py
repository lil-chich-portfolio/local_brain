import asyncio
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.api.schemas import ChatRequest, ChatResponse, IngestResponse
from app.core.rag_bot import RAGBot
from app.db.ingest import ingest_uploaded_file

router = APIRouter()


def _get_bot(request: Request) -> RAGBot:
    bot = getattr(request.app.state, "rag_bot", None)
    if bot is None:
        raise HTTPException(status_code=503, detail="RAGBot не инициализирован")
    return bot


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    bot = _get_bot(request)

    try:
        answer = await bot.ask(payload.question)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ошибка при обращении к Ollama/LLM: {exc}",
        ) from exc

    return ChatResponse(answer=answer)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...), request: Request = None) -> IngestResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Не указано имя файла")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Файл пуст")

    try:
        chunks_added, total_chunks = await asyncio.to_thread(
            ingest_uploaded_file, file.filename, content
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Ошибка индексации (проверьте Ollama и модель эмбеддингов): {exc}",
        ) from exc

    if request is not None:
        _get_bot(request)

    return IngestResponse(
        filename=file.filename,
        chunks_added=chunks_added,
        total_chunks=total_chunks,
    )
