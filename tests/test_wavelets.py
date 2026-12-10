import numpy as np
import pytest

from app.core.config import InferenceConfig, SignalConfig
from src.wavelets import (
    compute_icwt_matrix,
    decompose_into_frequency_bands,
    extract_sliding_windows,
)


@pytest.fixture
def fast_signal_config() -> SignalConfig:
    """Ускоренный конфиг для тестов (100 масштабов вместо 300 для быстрого прогона)."""
    return SignalConfig(
        fs=4.0,
        num_scales=100,
    )


def test_compute_icwt_matrix(fast_signal_config: SignalConfig) -> None:
    """Проверка форм матрицы ICWT и сетки частот."""
    signal = np.sin(np.linspace(0, 20 * np.pi, 3600))
    icwt_weighted, frequencies = compute_icwt_matrix(signal, config=fast_signal_config)

    assert icwt_weighted.shape == (fast_signal_config.num_scales, 3600)
    assert frequencies.shape == (fast_signal_config.num_scales,)
    assert not np.any(np.isnan(icwt_weighted))
    assert not np.any(np.isinf(icwt_weighted))


def test_decompose_into_three_bands(fast_signal_config: SignalConfig) -> None:
    """Проверка разложения на 3 стандартных частотных канала (Подход В) и калибровки размаха."""
    t = np.arange(3600) / fast_signal_config.fs
    # Смесь трёх частот из каждого диапазона (0.015 Гц, 0.05 Гц, 0.12 Гц)
    signal = (
        np.sin(2 * np.pi * 0.015 * t)
        + np.sin(2 * np.pi * 0.05 * t)
        + np.sin(2 * np.pi * 0.12 * t)
    )

    channels = decompose_into_frequency_bands(signal, config=fast_signal_config)

    assert channels.shape == (3, 3600)
    assert channels.dtype == np.float32
    assert not np.any(np.isnan(channels))
    assert not np.any(np.isinf(channels))
    # Размах (Peak-to-Peak) каждого восстановленного канала должен быть больше нуля
    assert all(np.ptp(ch) > 0 for ch in channels)


def test_decompose_dynamic_bands() -> None:
    """Проверка динамической перестройки количества каналов при изменении config.freq_bands."""
    custom_config = SignalConfig(
        fs=4.0,
        num_scales=100,
        freq_bands=((0.01, 0.05), (0.05, 0.15)),
    )
    signal = np.sin(np.linspace(0, 30 * np.pi, 3600))

    channels = decompose_into_frequency_bands(signal, config=custom_config)

    assert channels.shape == (2, 3600)
    assert channels.dtype == np.float32


def test_extract_sliding_windows() -> None:
    """Проверка нарезки на 29 окон (800 отсчётов, шаг 100) и защиты от короткого сигнала."""
    inf_config = InferenceConfig(window_size_samples=800, window_step_samples=100)
    multichannel = np.random.randn(3, 3600).astype(np.float32)

    windows = extract_sliding_windows(multichannel, inference_config=inf_config)

    assert windows.shape == (29, 3, 800)
    assert windows.dtype == np.float32

    # Проверка выброса ошибки, если сигнал короче размера окна
    short_signal = np.random.randn(3, 500).astype(np.float32)
    with pytest.raises(ValueError):
        extract_sliding_windows(short_signal, inference_config=inf_config)
