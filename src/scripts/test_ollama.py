import sys
import httpx

# Адрес API Ollama по умолчанию
OLLAMA_URL = "http://localhost:11434/api/generate"

# Модель, которую вы загрузили (замените на "mistral:7b", если выбрали её)
MODEL_NAME = "llama3.1:8b"

# Текст запроса к модели
PROMPT = "Привет! Кратко расскажи, что ты умеешь?"

def main():
    # Формируем тело запроса согласно документации Ollama API[reference:2]
    payload = {
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "stream": False,  # Обязательный параметр: получаем полный ответ сразу[reference:3]
    }

    try:
        # Отправляем POST-запрос к локальному API Ollama[reference:4]
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        # Проверяем, что HTTP-статус ответа успешный (200 OK)[reference:5]
        response.raise_for_status()

        # Извлекаем и выводим текстовый ответ модели[reference:6]
        result = response.json()
        print(result["response"])

    except requests.exceptions.ConnectionError:
        # Обработка ошибки, если Ollama не запущен[reference:7]
        print("Ошибка: Не удалось подключиться к Ollama.", file=sys.stderr)
        print("Убедитесь, что сервер Ollama запущен (выполните 'ollama serve' в другом терминале).", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.Timeout:
        print("Ошибка: Превышено время ожидания ответа от Ollama.", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"Произошла ошибка при запросе к Ollama: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyError:
        print("Ошибка: В ответе от Ollama отсутствует поле 'response'.", file=sys.stderr)
        print(f"Полученный ответ: {response.text}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()