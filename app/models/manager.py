"""
Modell Betöltő és Inferáló Modul.
Kezeli a betanított modellek memóriába töltését és a jóslások (predikciók) végrehajtását:
  1. ConvNet (CNN) — PyTorch konvolúciós neurális háló (.pt)
  2. SGDClassifier + StandardScaler — Scikit-Learn lineáris osztályozó (.joblib, a 8. labor alapján)

Lehetővé teszi az egyes modellek külön-külön futtatását, vagy a 2 modell párhuzamos
összehasonlítását ugyanarra a kézírásos mintára.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
from joblib import load as joblib_load
from typing import Dict, Any, List

from app.models.architectures import ConvNet, CLASSES, NUM_CLASSES, IDX_TO_CLASS

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ModelManager:
    def __init__(self, models_dir: str = 'saved_models'):
        self.models_dir = models_dir
        self.cnn_model = None
        self.sgd_pipeline = None
        self.metrics = {}
        self.load_models()

    def load_models(self):
        """A betanított súlyfájlok betöltése (PyTorch .pt és joblib .joblib)."""
        cnn_path = os.path.join(self.models_dir, 'cnn_model.pt')
        sgd_path = os.path.join(self.models_dir, 'sgd_model.joblib')
        metrics_path = os.path.join(self.models_dir, 'comparison_metrics.json')

        if os.path.exists(cnn_path):
            self.cnn_model = ConvNet(num_classes=NUM_CLASSES)
            self.cnn_model.load_state_dict(torch.load(cnn_path, map_location=DEVICE))
            self.cnn_model.to(DEVICE)
            self.cnn_model.eval()
            print("ConvNet (CNN) sikeresen betöltve.")

        if os.path.exists(sgd_path):
            # A 8. laborból ismert joblib.load használata a StandardScaler + SGDClassifier pipeline-hoz
            self.sgd_pipeline = joblib_load(sgd_path)
            print("SGDClassifier (+ StandardScaler) sikeresen betöltve.")

        if os.path.exists(metrics_path):
            with open(metrics_path, 'r', encoding='utf-8') as f:
                self.metrics = json.load(f)

    def predict_single(self, img_28x28: np.ndarray, model_type: str = 'cnn') -> Dict[str, Any]:
        """
        Egyetlen 28x28-as normalizált kép jóslása a kiválasztott modellel.
        """
        start_t = time.time()
        model_type = model_type.lower()

        if model_type == 'cnn' and self.cnn_model:
            tensor = torch.tensor(img_28x28, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                logits = self.cnn_model(tensor)
                probs = F.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
            elapsed_ms = (time.time() - start_t) * 1000.0
            return {
                "model": "ConvNet (CNN)",
                "prediction": IDX_TO_CLASS[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "inference_time_ms": round(elapsed_ms, 2),
                "top3": self._get_top3(probs)
            }

        elif model_type == 'sgd' and self.sgd_pipeline:
            # A 28x28-as képet 784 elemű vektorrá lapítjuk (flatten), ahogy a 8. laborban
            flat = img_28x28.reshape(1, -1)
            probs = self.sgd_pipeline.predict_proba(flat)[0]
            pred_idx = int(np.argmax(probs))
            elapsed_ms = (time.time() - start_t) * 1000.0
            return {
                "model": "SGDClassifier (Scikit-Learn)",
                "prediction": IDX_TO_CLASS[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "inference_time_ms": round(elapsed_ms, 2),
                "top3": self._get_top3(probs)
            }

        return {
            "model": model_type,
            "prediction": "?",
            "confidence": 0.0,
            "inference_time_ms": 0.0,
            "error": "A modell még nincs betanítva."
        }

    def compare_models(self, img_28x28: np.ndarray) -> Dict[str, Any]:
        """
        Ugyanarra a mintára mindkét modell lefuttatása és összehasonlítása.
        """
        return {
            "cnn": self.predict_single(img_28x28, 'cnn'),
            "sgd": self.predict_single(img_28x28, 'sgd')
        }

    def _get_top3(self, probs: np.ndarray) -> List[Dict[str, Any]]:
        """A 3 legvalószínűbb szimbólum kinyerése."""
        top_indices = np.argsort(probs)[::-1][:3]
        return [
            {"class": IDX_TO_CLASS[idx], "probability": round(float(probs[idx]) * 100, 1)}
            for idx in top_indices
        ]
