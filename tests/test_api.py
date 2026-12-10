import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.inference import ensemble_service
from src.model import MicrowaveMultiHeadCNN


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    """Тестовый клиент FastAPI с имитацией загрузки 5 моделей ансамбля."""

    def mock_load_models() -> None:
        in_channels = len(settings.signal.freq_bands)
        models = []
        for _ in range(settings.inference.num_folds):
            model = MicrowaveMultiHeadCNN(in_channels=in_channels, num_classes=2)
            model.eval()
            models.append(model)
        ensemble_service.models = models

    monkeypatch.setattr(ensemble_service, "load_models", mock_load_models)

    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client: TestClient) -> None:
    """Проверка корневого маршрута /health и статуса загрузки 5 моделей."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] == 5


def test_predict_json_array_success(client: TestClient) -> None:
    """Проверка эндпоинта POST /api/v1/predict с передачей массива сигнала (3600 отсчётов)."""
    t = np.arange(3600) / 4.0
    signal = (np.sin(2 * np.pi * 0.02 * t) + np.sin(2 * np.pi * 0.12 * t)).tolist()

    payload = {
        "signal": signal,
        "fs": 4.0,
        "stage_times": [0.0, 300.0, 600.0, 900.0],
    }

    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert 0.0 <= data["probability"] <= 1.0
    assert data["threshold"] == settings.inference.decision_threshold
    assert isinstance(data["is_positive"], bool)
    assert data["num_windows"] == 29
    assert len(data["window_probabilities"]) == 29


def test_predict_json_validation_error(client: TestClient) -> None:
    """Проверка отклонения некорректных данных (слишком короткий сигнал и неверный порядок меток)."""
    # Слишком короткий сигнал (< 800 отсчётов)
    short_payload = {
        "signal": [1.0] * 100,
        "fs": 4.0,
    }
    response_short = client.post("/api/v1/predict", json=short_payload)
    assert response_short.status_code == 422

    # Временные метки не по возрастанию
    bad_stages_payload = {
        "signal": [1.0] * 3600,
        "fs": 4.0,
        "stage_times": [0.0, 600.0, 300.0, 900.0],
    }
    response_stages = client.post("/api/v1/predict", json=bad_stages_payload)
    assert response_stages.status_code == 422


def test_predict_csv_upload_success(client: TestClient) -> None:
    """Проверка загрузки сырого CSV-файла прибора через POST /api/v1/predict/csv."""
    # Генерируем синтетический CSV в точном формате прибора (902 секунды при 4 Гц = 3608 строк + header + 2 footer)
    lines = ["Time;trdamb;trdant;i1;r1;s1;rs1;i2;r2;s2;rs2"]
    for i in range(3608):
        t_str = f"{i * 0.25:.2f}".replace(".", ",")
        val_str = f"{31.8 + 0.2 * np.sin(0.05 * i):.2f}".replace(".", ",")
        lines.append(f"{t_str};36,3;0;{val_str};29,5;0;0;;;;")
    lines.append("footer_1")
    lines.append("footer_2")
    csv_content = "\n".join(lines).encode("utf-8")

    files = {"file": ("test_patient.csv", csv_content, "text/csv")}
    form_data = {"stage_times_json": json.dumps([0.0, 300.0, 600.0, 900.0])}

    response = client.post("/api/v1/predict/csv", files=files, data=form_data)
    assert response.status_code == 200

    data = response.json()
    assert 0.0 <= data["probability"] <= 1.0
    assert data["num_windows"] == 29
