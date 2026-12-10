from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SignalConfig:
    """Параметры оцифровки и протокола обследования (Подход В: 3 частотных канала)."""

    fs: float = 4.0  # Частота дискретизации (Гц)
    stage_duration_sec: int = 300  # Базовая длительность одного этапа (5 мин)
    num_stages: int = 3  # Количество этапов (фон, проба, восстановление)
    wavelet_basis: str = "gaus8"  # Материнский вейвлет
    num_scales: int = 300  # Количество точек логарифмической масштабной сетки CWT
    freq_bands: tuple[tuple[float, float], ...] = (
        (0.009, 0.025),  # Канал 1: сверхнизкочастотный
        (0.025, 0.100),  # Канал 2: промежуточный
        (0.100, 0.150),  # Канал 3: высокочастотный
    )

    @property
    def freq_min(self) -> float:
        return min(f for band in self.freq_bands for f in band)

    @property
    def freq_max(self) -> float:
        return max(f for band in self.freq_bands for f in band)

    @property
    def total_duration_sec(self) -> int:
        return self.stage_duration_sec * self.num_stages  # 900 сек (15 мин)

    @property
    def expected_samples(self) -> int:
        return round(self.total_duration_sec * self.fs)  # 3600 отсчётов при fs=4.0


@dataclass
class InferenceConfig:
    """Параметры ансамбля 1D-CNN и скользящего окна (800 отсчётов, шаг 100)."""

    models_dir: Path = Path("models")
    num_folds: int = 5
    decision_threshold: float = (
        0.33  # Порог 1/3 (срабатывание при отклонении хотя бы на 1 этапе)
    )
    window_size_sec: int = 800  # Размер скользящего окна: 200 сек * 4 Гц = 800 отсчётов
    window_step_sec: int = 100  # Шаг скользящего окна: 25 сек * 4 Гц = 100 отсчётов


@dataclass
class Settings:
    project_name: str = "Microwave Brain Blood Flow Screening API"
    api_v1_prefix: str = "/api/v1"
    signal: SignalConfig = field(default_factory=SignalConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


settings = Settings()
