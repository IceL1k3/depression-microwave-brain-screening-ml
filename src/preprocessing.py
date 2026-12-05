import re
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample

from app.core.config import SignalConfig, settings


@dataclass
class SignalSample:
    """Контейнер для сырого СВЧ-сигнала одного обследования."""
    signal: np.ndarray                     # Одномерный массив непрерывного сигнала (отсчёты по последней оси)
    fs: float | None = None                # Частота дискретизации входного сигнала (Гц)
    stage_times: np.ndarray | None = None  # Временные метки этапов в секундах ([t0, t1, t2, t3])


def parse_radiometer_csv(
    csv_content: str,
    stage_times: np.ndarray | None = None,
    signal_col_idx: int = 3,               # Столбец 'r1' (Time=0, trdamb=1, trdant=2, i1=3 -> r1=3 после заполнения)
    missing_fill_value: float = 37.0,
) -> SignalSample:
    """
    Парсинг сырого CSV-файла СВЧ-радиометра (разделитель ';', десятичная запятая,
    пропуски ';;' заполняются значением по умолчанию).
    """
    lines = csv_content.strip().splitlines()
    if len(lines) < 4:
        raise ValueError("CSV-файл слишком короткий или пустой.")

    parsed_rows = []
    # Пропускаем заголовок и последние 2 служебные строки прибора
    for line in lines[1:-2]:
        cleaned = line.replace(",", ".")
        # Повторяем замену, чтобы корректно закрыть подряд идущие пропуски ';;;'
        while ";;" in cleaned:
            cleaned = cleaned.replace(";;", f";{missing_fill_value};")
        numbers = re.findall(r"[-+]?\d*\.?\d+", cleaned)
        if len(numbers) > signal_col_idx:
            parsed_rows.append([float(x) for x in numbers[: signal_col_idx + 1]])

    if not parsed_rows:
        raise ValueError("Не удалось извлечь числовые данные из CSV.")

    data = np.array(parsed_rows, dtype=np.float64)
    time_sec = data[:, 0]
    raw_signal = data[:, signal_col_idx]

    # Вычисляем фактическую частоту дискретизации по медиане шага времени
    dt = float(np.median(np.diff(time_sec)))
    detected_fs = round(1.0 / dt, 2) if dt > 0 else settings.signal.fs

    # Если заданы границы записи [t0, t1, t2, t3], обрезаем по протоколу и сдвигаем время к нулю (time_to_zero)
    if stage_times is not None and len(stage_times) >= 3:
        stage_times = np.asarray(stage_times, dtype=np.float64).copy()
        t_start_rec = stage_times
        t_end_rec = stage_times[-1]

        mask = (time_sec >= t_start_rec) & (time_sec <= t_end_rec)
        if np.any(mask):
            time_sec = time_sec[mask] - t_start_rec
            raw_signal = raw_signal[mask]
            stage_times -= t_start_rec
            if len(stage_times) > 3:
                stage_times = time_sec[-1]

    return SignalSample(
        signal=raw_signal,
        fs=detected_fs,
        stage_times=stage_times,
    )


def resample_to_target_fs(
    signal: np.ndarray,
    source_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Приведение сигнала к целевой частоте дискретизации модели (4.0 Гц)."""
    if np.isclose(source_fs, target_fs):
        return signal

    num_samples = int(round(signal.shape[-1] * (target_fs / source_fs)))
    return resample(signal, num_samples, axis=-1)


def extract_centered_window(
    signal: np.ndarray,
    fs: float,
    stage_times: np.ndarray | None = None,
    config: SignalConfig = settings.signal,
) -> np.ndarray:
    """
    Симметричное расширение вокруг функциональной пробы (t1..t2) до целевой длины
    expected_samples = total_duration_sec * fs (3600 отсчётов при 4 Гц).
    Сохраняет целостность непрерывного сигнала без разрывов и склеек.
    """
    expected_total_len = int(round(config.total_duration_sec * fs))
    total_samples = signal.shape[-1]

    if total_samples < expected_total_len:
        raise ValueError(
            f"Общая длина записи ({total_samples} отсчётов) меньше требуемых "
            f"{expected_total_len} отсчётов ({config.total_duration_sec} сек при {fs} Гц)."
        )

    if stage_times is None:
        if total_samples == expected_total_len:
            return signal
        pad_left = (total_samples - expected_total_len) // 2
        return signal[..., pad_left : pad_left + expected_total_len]

    if len(stage_times) < 3:
        raise ValueError("Ожидается минимум 3 временные метки в stage_times ([t0, t1, t2, ...]).")

    # Индексы начала и конца реальной функциональной пробы
    idx_probe_start = int(round(stage_times * fs))
    idx_probe_end = int(round(stage_times * fs))
    probe_len = idx_probe_end - idx_probe_start

    if probe_len <= 0:
        raise ValueError("Некорректные временные метки: конец пробы раньше её начала.")

    # Симметричный добор отсчётов слева и справа: (3600 - probe_len) / 2
    remaining_samples = expected_total_len - probe_len
    pad_left = remaining_samples // 2
    pad_right = remaining_samples - pad_left

    idx_start = idx_probe_start - pad_left
    idx_end = idx_probe_end + pad_right

    # Защита от выхода за границы массива
    if idx_start < 0:
        idx_start = 0
        idx_end = expected_total_len
    elif idx_end > total_samples:
        idx_end = total_samples
        idx_start = total_samples - expected_total_len

    return signal[..., idx_start:idx_end]


def preprocess_signal(
    sample: SignalSample,
    config: SignalConfig = settings.signal,
) -> np.ndarray:
    """
    Полный пайплайн первичной предобработки: ресемплинг к 4 Гц, удаление постоянной
    составляющей, симметричное центрирование вокруг пробы и Z-нормализация.
    """
    source_fs = sample.fs if sample.fs is not None else config.fs
    target_fs = config.fs

    # 1. Приведение к целевой частоте дискретизации модели (4.0 Гц)
    signal = resample_to_target_fs(sample.signal, source_fs=source_fs, target_fs=target_fs)

    # 2. Удаление постоянной составляющей
    signal = signal - np.mean(signal, axis=-1, keepdims=True)

    # 3. Симметричное выделение непрерывного окна (3600 отсчётов)
    windowed = extract_centered_window(
        signal=signal,
        fs=target_fs,
        stage_times=sample.stage_times,
        config=config,
    )

    # 4. Z-нормализация
    mean = np.mean(windowed, axis=-1, keepdims=True)
    std = np.std(windowed, axis=-1, keepdims=True)
    normalized = np.where(std > 1e-8, (windowed - mean) / std, 0.0)

    return normalized.astype(np.float32)
