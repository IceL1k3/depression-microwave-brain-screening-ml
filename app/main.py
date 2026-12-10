from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.api.v1.endpoints import router as api_v1_router
from app.core.config import settings
from app.services.inference import ensemble_service


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Загрузка 5 моделей ансамбля в память один раз при старте сервера."""
    ensemble_service.load_models()
    yield


app = FastAPI(
    title="depression-microwave-brain-screening",
    description="Система скрининга депрессивного расстройства на основе данных СВЧ-радиотермометрии головного мозга",
    version="1.0.0",
    lifespan=lifespan,
)

# Подключаем версионированный роутер (/api/v1/predict и /api/v1/predict/csv)
app.include_router(api_v1_router, prefix=settings.api_v1_prefix)


@app.get("/health", tags=["System"])
async def health_check() -> dict[str, str | int]:
    """Проверка работоспособности API сервера и статуса загруженных моделей."""
    return {
        "status": "healthy",
        "service": "depression-microwave-brain-screening",
        "models_loaded": len(ensemble_service.models),
        "device": str(ensemble_service.device),
    }


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
