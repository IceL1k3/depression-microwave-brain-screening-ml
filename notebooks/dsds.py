{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "50c1df8f",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": [
    "import numpy as np, torch\n",
    "from src.model import MicrowaveMultiHeadCNN\n",
    "from src.preprocessing import SignalSample, preprocess_signal\n",
    "from src.wavelets import decompose_into_frequency_bands, extract_sliding_windows\n",
    "\n",
    "# 1. Загружаем эталонный датасет (69, 3600, 3), на котором учились модели\n",
    "dat = np.load(\"micro_dataset.npz\")\n",
    "X_ref, y_ref = dat[\"X\"], dat[\"y\"]\n",
    "\n",
    "# 2. Считаем через наш новый пайплайн для 0-го испытуемого\n",
    "sub0 = subjects\n",
    "dt = float(np.median(np.diff(sub0.data[:, 0])))\n",
    "sample0 = SignalSample(signal=sub0.data[:, 1], fs=round(1.0 / dt, 2), stage_times=sub0.stagetime)\n",
    "bands_new = decompose_into_frequency_bands(preprocess_signal(sample0))  # (3, 3600)\n",
    "bands_ref = X_ref.T  # (3, 3600)\n",
    "\n",
    "for ch in range(3):\n",
    "    corr = np.corrcoef(bands_ref[ch], bands_new[ch])[0, 1]\n",
    "    print(f\"Канал {ch}: корреляция эталона и API = {corr:.4f}\")\n",
    "\n",
    "# 3. Проверяем метрики весов на эталонном X_ref (на 0-м здоровом и 0-м больном)\n",
    "models = [MicrowaveMultiHeadCNN(in_channels=3, num_classes=2) for _ in range(5)]\n",
    "for f, m in enumerate(models, 1):\n",
    "    m.load_state_dict(torch.load(rf\"C:\\projects\\depression-microwave-brain-screening-ml\\models\\model_fold_{f}.pt\", map_location=\"cpu\", weights_only=True))\n",
    "    m.eval()\n",
    "\n",
    "for idx in [np.where(y_ref == 0)[0][0], np.where(y_ref == 1)[0][0]]:\n",
    "    wins = extract_sliding_windows(X_ref[idx].T)\n",
    "    tx = torch.from_numpy(wins)\n",
    "    with torch.no_grad():\n",
    "        prob = np.mean([torch.softmax(m(tx), dim=-1)[:, 1].mean().item() for m in models])\n",
    "    print(f\"Эталонный micro_dataset.npz (true_y={y_ref[idx]}) -> pred_prob={prob:.4f}\")\n"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
