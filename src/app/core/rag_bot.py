from __future__ import annotations

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.config import CHROMA_DIR, COLLECTION_NAME
from app.core.llm import get_llm
from app.core.prompts import RAG_PROMPT
from app.db.ingest import get_embedding_model


def format_docs(docs: list[Document]) -> str:
    """Склеивает найденные чанки в один текст с указанием источника и страницы."""
    if not docs:
        return ""
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[Источник: {source}, стр. {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


class RAGBot:
    def __init__(self, temperature: float = 0.2) -> None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self.vectorstore = Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding_model(),
        )

        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

        self.llm = get_llm(temperature=temperature)

        self.chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

    async def ask(self, question: str) -> str:
        """Отвечает на вопрос пользователя по базе знаний."""
        question = (question or "").strip()
        if not question:
            return "Пожалуйста, задайте вопрос."

        if self.collection.count() == 0:
            return "Я пока ничего не знаю. База знаний пуста."

        return await self.chain.ainvoke(question)
