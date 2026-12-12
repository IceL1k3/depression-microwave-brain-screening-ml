import numpy as np
import pywt

from app.core.config import InferenceConfig, SignalConfig, settings


def compute_icwt_matrix(
    signal: np.ndarray,
    config: SignalConfig = settings.signal,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Прямое непрерывное вейвлет-преобразование (CWT) на логарифмической сетке масштабов
    из config.num_scales с взвешиванием на шаг интеграла dA для реконструкции (ICWT).

    Возвращает:
        icwt_weighted: Матрица для обратного преобразования (cwt * dA / A^1.5).
        frequencies: Массив частот (Гц), соответствующих масштабам A.
    """
    sampling_period = 1.0 / config.fs
    fc = pywt.central_frequency(config.wavelet_basis)

    # Границы масштабов от высокой частоты f_max к низкой f_min
    a1 = fc / (sampling_period * config.freq_max)
    a2 = fc / (sampling_period * config.freq_min)

    ln_a = np.linspace(np.log(a1), np.log(a2), config.num_scales)
    scales = np.exp(ln_a)
    frequencies = fc / (sampling_period * scales)

    # Шаг изменения масштаба dA для численного интегрирования на логарифмической сетке
    da = np.diff(scales)
    da = np.append(da, da[-1])

    cwt_coeffs, _ = pywt.cwt(
        signal,
        scales,
        config.wavelet_basis,
        sampling_period=sampling_period,
    )
    icwt_weighted = cwt_coeffs * (da[:, None] / (scales[:, None] ** 1.5))

    return icwt_weighted, frequencies


def decompose_into_frequency_bands(
    signal: np.ndarray,
    config: SignalConfig = settings.signal,
) -> np.ndarray:
    """
    Разложение предобработанного 1D-сигнала на частотные каналы из config.freq_bands
    с калибровкой амплитуды по размаху (Peak-to-Peak) относительно общего сигнала.

    Возвращает массив формы (len(config.freq_bands), N) типа float32.
    """
    if signal.ndim != 1:
        raise ValueError(f"Ожидается одномерный сигнал, получена форма {signal.shape}.")

    original_centered = signal - np.mean(signal)

    icwt_weighted, frequencies = compute_icwt_matrix(
        signal=original_centered,
        config=config,
    )

    band_indices = [
        np.argwhere((frequencies > f_low) & (frequencies < f_high)).flatten()
        for f_low, f_high in config.freq_bands
    ]
    total_indices = np.argwhere(
        (frequencies > config.freq_min) & (frequencies < config.freq_max)
    ).flatten()

    if any(len(idx) == 0 for idx in band_indices) or len(total_indices) == 0:
        raise ValueError(
            "Не найдены масштабы для одного из заданных частотных диапазонов."
        )

    raw_band_signals = [
        np.sum(icwt_weighted[idx, :].real, axis=0) for idx in band_indices
    ]
    
        # Поканальная Z-нормализация (Mean 0, Std 1) после ICWT — идентично export_subjects_to_cnn
    calibrated_channels = []
    for sig in raw_band_signals:
        mean = float(np.mean(sig))
        std = float(np.std(sig)) + 1e-8
        calibrated_channels.append((sig - mean) / std)

    return np.stack(calibrated_channels, axis=0).astype(np.float32)



def extract_sliding_windows(
    multichannel_signal: np.ndarray,
    inference_config: InferenceConfig = settings.inference,
) -> np.ndarray:
    """
    Нарезка многоканального сигнала (C, N) на перекрывающиеся скользящие окна
    с поканальной Z-нормализацией внутри каждого окна (идентично SlidingWindowDataset при обучении).

    Возвращает батч тензоров формы (num_windows, C, window_size) типа float32.
    """
    if multichannel_signal.ndim != 2:
        raise ValueError(
            f"Ожидается 2D-массив (channels, samples), получена форма {multichannel_signal.shape}."
        )

    _, total_samples = multichannel_signal.shape
    window_size = inference_config.window_size_samples
    step_size = inference_config.window_step_samples

    if total_samples < window_size:
        raise ValueError(
            f"Длина сигнала ({total_samples}) меньше размера окна ({window_size})."
        )

    windows = []
    for start in range(0, total_samples - window_size + 1, step_size):
        window = multichannel_signal[:, start : start + window_size]

        # Поканальная Z-нормализация внутри окна (как в __getitem__ при обучении)
        mean = np.mean(window, axis=-1, keepdims=True)
        std = np.std(window, axis=-1, keepdims=True) + 1e-8
        norm_window = (window - mean) / std
        windows.append(norm_window)

    return np.stack(windows, axis=0).astype(np.float32)
