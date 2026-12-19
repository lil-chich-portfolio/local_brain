import argparse
import sys

from app.db.ingest import ingest_knowledge_base


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка PDF в векторную базу знаний")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Удалить существующую коллекцию перед загрузкой",
    )
    args = parser.parse_args()

    try:
        ingest_knowledge_base(reset=args.reset)
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(
            f"Ошибка при обращении к Ollama/ChromaDB: {exc}\n"
            f"Проверьте, что Ollama запущен и модель '{'nomic-embed-text'}' скачана.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
