import sys

from app.core.rag_bot import RAGBot


def main() -> None:
    print("Инициализация RAGBot...")
    try:
        bot = RAGBot()
    except Exception as exc:
        print(f"Ошибка инициализации: {exc}", file=sys.stderr)
        print(
            "Проверьте, что Ollama запущен, модели скачаны, а база знаний загружена (ingest_cli.py).",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Готово. Введите вопрос (или 'exit' для выхода).\n")
    while True:
        try:
            question = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        try:
            answer = bot.ask(question)
            print(f"\nБот: {answer}\n")
        except Exception as exc:
            print(f"Ошибка при генерации ответа: {exc}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
