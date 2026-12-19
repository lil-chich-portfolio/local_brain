from __future__ import annotations

import sys
from pathlib import Path

import httpx

from app.config import API_URL

CHAT_ENDPOINT = f"{API_URL}/chat"
INGEST_ENDPOINT = f"{API_URL}/ingest"
HEALTH_ENDPOINT = f"{API_URL}/health"

TIMEOUT = httpx.Timeout(connect=5.0, read=180.0, write=30.0, pool=5.0)


def print_banner() -> None:
    print("=" * 60)
    print(" LocalBrain CLI — локальный RAG-ассистент")
    print(f" API: {API_URL}")
    print(" Команды:")
    print("   exit / quit / q     — выход")
    print("   /ingest <путь>      — загрузить PDF/TXT/MD в базу знаний")
    print("=" * 60)


def check_api_health(client: httpx.Client) -> bool:
    try:
        r = client.get(HEALTH_ENDPOINT, timeout=5.0)
        return r.status_code == 200
    except httpx.RequestError:
        return False


def handle_ingest(client: httpx.Client, raw_path: str) -> None:
    path_str = raw_path.strip().strip('"').strip("'")
    path = Path(path_str)

    if not path.exists() or not path.is_file():
        print(f"Ошибка: файл не найден: {path}")
        return

    print(f"Загрузка '{path.name}' в базу знаний... (может занять время)")
    try:
        with path.open("rb") as f:
            response = client.post(
                INGEST_ENDPOINT,
                files={"file": (path.name, f, "application/octet-stream")},
            )
    except httpx.RequestError as exc:
        print(f"Ошибка соединения с API: {exc}", file=sys.stderr)
        return

    if response.status_code == 200:
        data = response.json()
        print(
            f"Готово: файл '{data['filename']}', "
            f"добавлено чанков: {data['chunks_added']}, "
            f"всего в базе: {data['total_chunks']}"
        )
    else:
        detail = response.json().get("detail", response.text)
        print(f"Ошибка ({response.status_code}): {detail}", file=sys.stderr)


def handle_question(client: httpx.Client, question: str) -> None:
    print("Бот думает...", end="", flush=True)
    try:
        response = client.post(CHAT_ENDPOINT, json={"question": question})
    except httpx.TimeoutException:
        print("\r" + " " * 20 + "\r", end="")
        print("Ошибка: превышено время ожидания ответа от API.", file=sys.stderr)
        return
    except httpx.RequestError as exc:
        print("\r" + " " * 20 + "\r", end="")
        print(
            f"Ошибка соединения с API ({API_URL}): {exc}\n"
            "Убедитесь, что сервер запущен: uv run uvicorn app.main:app --reload",
            file=sys.stderr,
        )
        return

    print("\r" + " " * 20 + "\r", end="")

    if response.status_code == 200:
        answer = response.json().get("answer", "")
        print(f"Бот: {answer}")
    else:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        print(f"Ошибка API ({response.status_code}): {detail}", file=sys.stderr)


def main() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    print_banner()

    with httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
        if not check_api_health(client):
            print(
                f"Внимание: API по адресу {API_URL} недоступен.\n"
                "Запустите сервер в другом терминале:\n"
                "  uv run uvicorn app.main:app --reload\n"
                "Продолжаем — запросы будут повторяться при вводе.",
                file=sys.stderr,
            )

        while True:
            try:
                user_input = input("\nВы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nВыход.")
                break

            if not user_input:
                continue

            if user_input.lower() in {"exit", "quit", "q"}:
                print("Выход.")
                break

            if user_input.lower().startswith("/ingest"):
                _, _, rest = user_input.partition(" ")
                if not rest.strip():
                    print("Использование: /ingest путь/к/файлу.pdf")
                    continue
                handle_ingest(client, rest)
                continue

            handle_question(client, user_input)


if __name__ == "__main__":
    main()
