import json
import subprocess
import sys
import time
from pathlib import Path

import requests

# Конфигурация демонстрационного прогона
CSV_PATH = Path("data/sample_signal.csv")
STAGE_TIMES_MIN = (7, 17, 22, 32)
STAGE_TIMES = [t * 60.0 for t in STAGE_TIMES_MIN]
HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"


def wait_for_server(timeout_sec: int = 20) -> bool:
    """Ожидание готовности сервера через эндпоинт /health."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            resp = requests.get(f"{BASE_URL}/health", timeout=1)
            if resp.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            time.sleep(0.5)
    return False


def main() -> None:
    if not CSV_PATH.exists():
        print(f"[Ошибка] Тестовый файл не найден: {CSV_PATH}")
        sys.exit(1)

    print(f"1. Запуск сервера на {BASE_URL}...")
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    try:
        if not wait_for_server():
            print("[Ошибка] Сервер не успел подняться за отведённое время.")
            sys.exit(1)

        print(
            "2. Сервер готов (5 моделей ансамбля загружены). Отправка POST-запроса с CSV..."
        )
        with CSV_PATH.open("rb") as f:
            files = {"file": (CSV_PATH.name, f, "text/csv")}
            data = {"stage_times_json": json.dumps(STAGE_TIMES)}
            response = requests.post(
                f"{BASE_URL}/api/v1/predict/csv", files=files, data=data, timeout=30
            )

        print(f"3. Ответ сервера (HTTP {response.status_code}):")
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))

    finally:
        print("4. Остановка фонового сервера...")
        server_proc.terminate()
        server_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
