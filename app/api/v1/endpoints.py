import json

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.api.v1.schemas import ScreeningPredictResponse, SignalPredictRequest
from app.services.inference import ensemble_service

router = APIRouter()


@router.post("/predict", response_model=ScreeningPredictResponse, tags=["Screening"])
def predict_signal(payload: SignalPredictRequest) -> ScreeningPredictResponse:
    """Скрининг СВЧ-сигнала, переданного в виде JSON-массива."""
    try:
        return ensemble_service.predict_from_array(
            signal=np.asarray(payload.signal, dtype=np.float64),
            fs=payload.fs,
            stage_times=payload.stage_times,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка инференса: {exc}")


@router.post(
    "/predict/csv", response_model=ScreeningPredictResponse, tags=["Screening"]
)
async def predict_csv_file(
    file: UploadFile = File(..., description="Сырой CSV-файл СВЧ-радиометра"),
    stage_times_json: str | None = Form(
        default=None,
        description='JSON-список временных меток этапов в секундах, например: "[0, 300, 600, 900]"',
    ),
) -> ScreeningPredictResponse:
    """Скрининг напрямую из загруженного CSV-файла прибора."""
    try:
        raw_bytes = await file.read()
        try:
            csv_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            csv_text = raw_bytes.decode("cp1251")

        stage_times: list[float] | None = None
        if stage_times_json:
            parsed = json.loads(stage_times_json)
            if not isinstance(parsed, list):
                raise ValueError("stage_times_json должен быть JSON-списком чисел.")
            stage_times = [float(x) for x in parsed]

        return ensemble_service.predict_from_csv(
            csv_content=csv_text,
            stage_times=stage_times,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Ошибка обработки CSV: {exc}"
        ) from exc
