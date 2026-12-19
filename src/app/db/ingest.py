from __future__ import annotations

import uuid
from pathlib import Path
from typing import Iterable

import chromadb
import io
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from tqdm import tqdm


from app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    KNOWLEDGE_BASE_DIR,
    OLLAMA_URL,
)


CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
BATCH_SIZE = 32


def get_chroma_collection(reset: bool = False):
    """Возвращает коллекцию ChromaDB. При reset=True пересоздаёт её."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if reset:
        existing_names = [col.name for col in client.list_collections()]
        if COLLECTION_NAME in existing_names:
            client.delete_collection(name=COLLECTION_NAME)

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_embedding_model() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=OLLAMA_URL,
        model=EMBED_MODEL,
    )


def load_pdfs_from_dir(directory: Path) -> list:
    """Читает все PDF из папки через PyPDFLoader."""
    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"В папке {directory} не найдено PDF-файлов.")

    docs = []
    for pdf_path in tqdm(pdf_files, desc="Чтение PDF"):
        loader = PyPDFLoader(str(pdf_path))
        page_docs = loader.load()
        for doc in page_docs:
            if not doc.page_content or not doc.page_content.strip():
                continue
            doc.metadata["source"] = pdf_path.name
            docs.append(doc)

    if not docs:
        raise ValueError("PDF прочитаны, но текста в них не найдено (возможно, это сканы).")
    return docs


def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content and c.page_content.strip()]


def _batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _embed_and_add_chunks(chunks: list, collection, embedding_model) -> int:
    """Векторизует чанки батчами и добавляет их в коллекцию ChromaDB."""
    added = 0
    for batch in tqdm(list(_batched(chunks, BATCH_SIZE)), desc="Батчи эмбеддингов"):
        texts = [c.page_content for c in batch]
        metadatas = []
        ids = []

        for idx, chunk in enumerate(batch):
            meta = chunk.metadata or {}
            metadatas.append(
                {
                    "source": str(meta.get("source", "unknown")),
                    "page": int(meta.get("page", 0)) + 1,
                    "chunk_index": int(meta.get("chunk_index", idx)),
                }
            )
            ids.append(uuid.uuid4().hex)

        embeddings = embedding_model.embed_documents(texts)

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        added += len(batch)
    return added


def ingest_knowledge_base(
    source_dir: Path | None = None,
    reset: bool = False,
) -> int:
    """
    Полный пайплайн: PDF -> чанки -> эмбеддинги -> ChromaDB.
    Возвращает количество добавленных чанков.
    """
    source_dir = source_dir or KNOWLEDGE_BASE_DIR
    if not source_dir.exists():
        raise FileNotFoundError(f"Папка базы знаний не найдена: {source_dir}")

    print(f"1/4 Чтение PDF из {source_dir} ...")
    docs = load_pdfs_from_dir(source_dir)
    print(f"    Загружено страниц с текстом: {len(docs)}")

    print("2/4 Разбиение на чанки ...")
    chunks = split_documents(docs)
    print(
        f"    Чанков: {len(chunks)} "
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )

    print("3/4 Инициализация ChromaDB и модели эмбеддингов ...")
    collection = get_chroma_collection(reset=reset)
    embedding_model = get_embedding_model()

    print("4/4 Векторизация и добавление в ChromaDB ...")
    added = _embed_and_add_chunks(chunks, collection, embedding_model)
    total = collection.count()
    print(f"Готово. Добавлено чанков: {added}. Всего в коллекции: {total}")

    return added


def ingest_uploaded_file(filename: str, content: bytes) -> tuple[int, int]:
    """
    Читает загруженный файл, режет на чанки и добавляет в ChromaDB.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": i},
                    )
                )
    elif suffix in {".txt", ".md"}:
        text = content.decode("utf-8", errors="replace")
        if not text.strip():
            raise ValueError("Файл пуст.")
        docs = [Document(page_content=text, metadata={"source": filename, "page": 0})]
    else:
        raise ValueError(
            f"Неподдерживаемый формат '{suffix}'. Разрешены: .pdf, .txt, .md"
        )

    if not docs:
        raise ValueError("В файле не найдено текста (возможно, это скан).")

    chunks = split_documents(docs)
    if not chunks:
        raise ValueError("После разбиения не осталось текстовых чанков.")

    collection = get_chroma_collection(reset=False)
    embedding_model = get_embedding_model()
    added = _embed_and_add_chunks(chunks, collection, embedding_model)
    return added, collection.count()
