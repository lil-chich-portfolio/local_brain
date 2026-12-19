import sys
import httpx

from app.config import MODEL_NAME, OLLAMA_URL


GENERATE_ENDPOINT = f"{OLLAMA_URL}/api/generate"
PROMPT = "Привет! Кратко расскажи, что ты умеешь?"


def main() -> None:
    """Тестовый запрос к LLM"""

    payload = {
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "stream": False,
    }

    try:
        with httpx.Client(timeout=120.0, trust_env=False) as client:
            response = client.post(GENERATE_ENDPOINT, json=payload)
            response.raise_for_status()

            data = response.json()
            print(data["response"])

    except httpx.ConnectError:
        print(
            f"Ошибка: не удалось подключиться к Ollama по адресу {OLLAMA_URL}.\n"
            "Убедитесь, что сервер запущен (выполните 'ollama serve').",
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.TimeoutException:
        print("Ошибка: превышено время ожидания ответа от Ollama.", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        print(
            f"Ошибка HTTP {exc.response.status_code}: {exc.response.text}",
            file=sys.stderr,
        )
        sys.exit(1)
    except httpx.RequestError as exc:
        print(f"Ошибка при запросе к Ollama: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyError:
        print(
            f"Ошибка: в ответе отсутствует поле 'response': {response.text}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
