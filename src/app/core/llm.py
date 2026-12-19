from langchain_ollama import ChatOllama

from app.config import MODEL_NAME, OLLAMA_URL


def get_llm(temperature: float = 0.2) -> ChatOllama:
    """Возвращает настроенную модель Ollama для генерации ответов."""
    return ChatOllama(
        base_url=OLLAMA_URL,
        model=MODEL_NAME,
        temperature=temperature,
    )
