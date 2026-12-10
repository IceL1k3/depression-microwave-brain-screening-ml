from pydantic import BaseModel, Field, field_validator


class SignalPredictRequest(BaseModel):
    """Схема запроса для скрининга оцифрованного СВЧ-сигнала в формате JSON."""

    signal: list[float] = Field(
        ...,
        min_length=800,
        description="Одномерный массив значений СВЧ-сигнала (минимум 800 отсчётов)",
    )
    fs: float | None = Field(
        default=4.0,
        gt=0,
        description="Частота дискретизации входного сигнала в Гц (по умолчанию 4.0 Гц)",
    )
    stage_times: list[float] | None = Field(
        default=None,
        description="Временные метки этапов в секундах: [t0_start, t1_probe_start, t2_probe_end, t3_end]",
    )

    @field_validator("stage_times")
    @classmethod
    def validate_stage_times(cls, value: list[float] | None) -> list[float] | None:
        if value is not None:
            if len(value) < 3:
                raise ValueError(
                    "stage_times должен содержать минимум 3 временные метки [t0, t1, t2, ...]."
                )
            if value != sorted(value):
                raise ValueError(
                    "Временные метки в stage_times должны идти строго по возрастанию."
                )
        return value


class ScreeningPredictResponse(BaseModel):
    """Схема ответа скринингового ансамбля 1D-CNN."""

    probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Итоговая усреднённая вероятность целевого класса (Soft Voting по 5 фолдам и окнам)",
    )
    threshold: float = Field(
        ...,
        description="Калиброванный порог принятия решений (0.33)",
    )
    is_positive: bool = Field(
        ...,
        description="Результат скрининга: True, если probability >= threshold",
    )
    num_windows: int = Field(
        ...,
        gt=0,
        description="Количество проанализированных скользящих окон",
    )
    window_probabilities: list[float] = Field(
        ...,
        description="Динамика предсказанной вероятности по каждому скользящему окну",
    )
