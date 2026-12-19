# LocalBrain — локальный RAG-ассистент с базой знаний

**LocalBrain** — приватный чат-бот, работающий полностью оффлайн на вашем компьютере. Приложение не отправляет данные наружу: LLM и эмбеддинги запускаются локально через Ollama, а ответы строятся по вашим документам (PDF/TXT/MD) с использованием RAG и векторной базы ChromaDB.

## Возможности

- Полностью локальный запуск LLM (`llama3.1:8b` / `mistral:7b`) и эмбеддингов (`bge-m3` / `nomic-embed-text`) через Ollama
- Индексация базы знаний: чтение PDF/TXT/MD, разбиение на чанки (`chunk_size=500`, `overlap=100`), векторизация и сохранение в ChromaDB
- RAG-поиск: нахождение `k` релевантных чанков и генерация ответа строго по контексту (`temperature=0.2`)
- REST API на FastAPI: `/chat`, `/ingest`, `/health` + Swagger UI
- CLI-клиент с интерактивным диалогом и загрузкой файлов в базу знаний
- Персистентное хранение векторов в `src/data/chroma` (переживает перезапуск)
- Контейнеризация: `Dockerfile` и `docker-compose.yaml`
- Управление зависимостями через `uv`

## Стек

| Компонент | Технологии |
| :--- | :--- |
| Язык | Python 3.10+ |
| LLM и эмбеддинги | Ollama (`llama3.1:8b`, `bge-m3` / `nomic-embed-text`) |
| RAG-оркестрация | LangChain (`langchain-core`, `langchain-ollama`, `langchain-chroma`, `langchain-text-splitters`) |
| Векторная БД | ChromaDB (`PersistentClient`) |
| API-сервер | FastAPI, Uvicorn, Pydantic |
| HTTP-клиент | httpx |
| Парсинг PDF | pypdf (`PyPDFLoader`) |
| Контейнеризация | Docker, Docker Compose |
| Пакетный менеджер | uv |

## Быстрый старт (локально, рекомендуется для разработки)

### 1. Клонирование

```bash
git clone <url-репозитория>
cd local_brain