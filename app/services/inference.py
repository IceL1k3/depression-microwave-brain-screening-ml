import numpy as np
import torch

from app.core.config import InferenceConfig, SignalConfig, settings
from src.model import MicrowaveMultiHeadCNN
from src.preprocessing import SignalSample, parse_radiometer_csv, preprocess_signal
from src.wavelets import decompose_into_frequency_bands, extract_sliding_windows


class ScreeningEnsembleService:
    """Сервис инференса на базе ансамбля из 5 моделей 1D-CNN (Soft Voting)."""

    def __init__(
        self,
        inference_config: InferenceConfig = settings.inference,
        signal_config: SignalConfig = settings.signal,
    ) -> None:
        self.inference_config = inference_config
        self.signal_config = signal_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: list[MicrowaveMultiHeadCNN] = []

    def load_models(self) -> None:
        """Загрузка чекпоинтов model_fold_1.pt ... model_fold_N.pt в память."""
        loaded_models: list[MicrowaveMultiHeadCNN] = []
        in_channels = len(self.signal_config.freq_bands)

        for fold_idx in range(1, self.inference_config.num_folds + 1):
            weight_path = self.inference_config.models_dir / f"model_fold_{fold_idx}.pt"
            if not weight_path.exists():
                raise FileNotFoundError(f"Файл весов не найден: {weight_path}")

            model = MicrowaveMultiHeadCNN(in_channels=in_channels, num_classes=2)
            state_dict = torch.load(
                weight_path, map_location=self.device, weights_only=True
            )
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            loaded_models.append(model)

        self.models = loaded_models

    def _predict_windows(
        self, windows_batch: np.ndarray
    ) -> dict[str, float | bool | int | list[float]]:
        """Прогон батча (num_windows, 3, 800) через 5 моделей и Soft Voting."""
        if not self.models:
            raise RuntimeError(
                "Модели не загружены. Вызовите load_models() перед инференсом."
            )

        tensor_x = torch.from_numpy(windows_batch).to(self.device)
        fold_probs_list: list[np.ndarray] = []

        with torch.no_grad():
            for model in self.models:
                logits = model(tensor_x)
                probs = torch.softmax(logits, dim=-1)[
                    :, 1
                ]  # Индекс 1: целевой класс (Депрессия)
                fold_probs_list.append(probs.cpu().numpy())

        # Матрица вероятностей (num_folds, num_windows) -> усреднение по фолдам
        all_fold_probs = np.stack(fold_probs_list, axis=0)
        window_mean_probs = np.mean(all_fold_probs, axis=0)

        # Итоговый Soft Voting по всем скользящим окнам
        final_probability = float(np.mean(window_mean_probs))
        is_positive = final_probability >= self.inference_config.decision_threshold

        return {
            "probability": round(final_probability, 4),
            "threshold": self.inference_config.decision_threshold,
            "is_positive": bool(is_positive),
            "num_windows": int(windows_batch.shape[0]),
            "window_probabilities": [round(float(p), 4) for p in window_mean_probs],
        }

    def predict_from_array(
        self,
        signal: np.ndarray,
        fs: float | None = None,
        stage_times: list[float] | None = None,
    ) -> dict[str, float | bool | int | list[float]]:
        """Полный пайплайн инференса от сырого массива сигнала."""
        stages_arr = (
            np.asarray(stage_times, dtype=np.float64)
            if stage_times is not None
            else None
        )
        sample = SignalSample(signal=signal, fs=fs, stage_times=stages_arr)

        preprocessed = preprocess_signal(sample, config=self.signal_config)
        bands = decompose_into_frequency_bands(preprocessed, config=self.signal_config)
        windows = extract_sliding_windows(bands, inference_config=self.inference_config)

        return self._predict_windows(windows)

    def predict_from_csv(
        self,
        csv_content: str,
        stage_times: list[float] | None = None,
    ) -> dict[str, float | bool | int | list[float]]:
        """Полный пайплайн инференса напрямую из сырого CSV-файла СВЧ-радиометра."""
        stages_arr = (
            np.asarray(stage_times, dtype=np.float64)
            if stage_times is not None
            else None
        )
        sample = parse_radiometer_csv(csv_content=csv_content, stage_times=stages_arr)

        preprocessed = preprocess_signal(sample, config=self.signal_config)
        bands = decompose_into_frequency_bands(preprocessed, config=self.signal_config)
        windows = extract_sliding_windows(bands, inference_config=self.inference_config)

        return self._predict_windows(windows)


ensemble_service = ScreeningEnsembleService()
