# tests/test_preprocessing.py
import numpy as np
import pytest

from app.core.config import SignalConfig
from src.preprocessing import (
    SignalSample,
    extract_centered_window,
    parse_radiometer_csv,
    preprocess_signal,
    resample_to_target_fs,
)


@pytest.fixture
def custom_config():
    """Фикстура для изоляции настроек теста от глобальных."""
    # total_duration_sec является свойством (property), передавать его в конструктор не нужно
    return SignalConfig(
        fs=4.0,
        stage_duration_sec=300,
        num_stages=3,
    )


def test_parse_radiometer_csv_decimal_and_missing() -> None:
    """Проверка парсинга реального формата CSV прибора (Time;trdamb;trdant;i1;r1...) с пропусками."""
    csv_data = """Time;trdamb;trdant;i1;r1;s1;rs1;i2;r2;s2;rs2
1,75;36,3;0;;29,41;;0;;;;
5,75;36,31;0;31,83;29,57;0;0;;;;
6,0;36,31;0;31,86;29,89;0;0;;;;
6,25;36,31;0;31,88;29,73;0;0;;;;
footer_1
footer_2
"""
    # Берём индекс 3 (столбец i1):
    # строка 1 -> пропуск ';;' заменяется на 37.0
    # строки 2..4 -> 31.83, 31.86, 31.88
    sample = parse_radiometer_csv(csv_content=csv_data, signal_col_idx=3)

    expected_signal = np.array([37.0, 31.83, 31.86, 31.88], dtype=np.float64)

    assert np.allclose(sample.signal, expected_signal)
    assert sample.fs == 4.0


def test_resample_to_target_fs():
    """Проверка уменьшения частоты дискретизации вдвое."""
    source_fs = 8.0
    target_fs = 4.0
    # Сигнал: 16 отсчётов (2 секунды при 8 Гц)
    signal = np.sin(np.linspace(0, 4 * np.pi, 16))

    resampled = resample_to_target_fs(signal, source_fs, target_fs)

    assert resampled.shape == (8,)
    # Проверка, что значения не превратились в NaN
    assert not np.any(np.isnan(resampled))


def test_extract_centered_window_nonstandard_probe(custom_config):
    """Проверка выхода ровно на 3600 отсчётов при нестандартной длине пробы."""
    fs = custom_config.fs
    total_len = 5000  # Исходный сигнал длиннее требуемых 3600
    signal = np.arange(total_len, dtype=np.float64)

    # Сдвигаем пробу вглубь сигнала (t1=400 сек), чтобы избежать клиппинга по индексу 0
    # и проверить симметрию расширения.
    t1_sec = 400.0

    # Сценарий 1: Проба 1170 отсчётов
    probe_len_1 = 1170
    stage_times_1 = np.array([0.0, t1_sec, t1_sec + probe_len_1 / fs], dtype=np.float64)
    window_1 = extract_centered_window(signal, fs, stage_times_1, custom_config)
    assert window_1.shape == (3600,)
    # Проверка, что окно не пустое и имеет нужную длину
    assert np.all(np.diff(window_1) == 1)

    # Сценарий 2: Проба 1340 отсчётов
    probe_len_2 = 1340
    stage_times_2 = np.array([0.0, t1_sec, t1_sec + probe_len_2 / fs], dtype=np.float64)
    window_2 = extract_centered_window(signal, fs, stage_times_2, custom_config)
    assert window_2.shape == (3600,)
    assert np.all(np.diff(window_2) == 1)


def test_preprocess_signal_full_pipeline(custom_config):
    """Проверка полного пайплайна: тип, форма, отсутствие NaN."""
    # Создаем сырой сигнал с fs=8.0 Гц
    raw_fs = 8.0
    raw_signal = np.sin(np.linspace(0, 100 * np.pi, 7200)) + 5.0
    sample = SignalSample(signal=raw_signal, fs=raw_fs)

    processed = preprocess_signal(sample, config=custom_config)

    assert isinstance(processed, np.ndarray)
    assert processed.shape == (3600,)
    assert processed.dtype == np.float32
    assert not np.any(np.isnan(processed))
    assert not np.any(np.isinf(processed))

    # После Z-нормализации среднее должно быть близко к 0, а std к 1
    assert np.isclose(np.mean(processed), 0.0, atol=1e-3)
    assert np.isclose(np.std(processed), 1.0, atol=1e-3)
