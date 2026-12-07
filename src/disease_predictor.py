"""Model loading and prediction (OOP backend).

Edit MODEL_REGISTRY below if your file names or training-time preprocessing differ.
"""
import json
import threading
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# The 11 classes selected in Notebook 01 (same order as data_meta/class_names.json).
DEFAULT_CLASSES = [
    "potato leaf", "potato early blight", "potato late blight",
    "tomato leaf", "tomato early blight", "tomato late blight", "tomato leaf mold",
    "corn leaf", "corn gray leaf spot", "corn northern leaf blight", "corn rust",
]

# display name -> (file in models/, preprocessing used during training)
MODEL_REGISTRY = {
    "MobileNetV2":    ("mobilenetv2_final.keras",    "mobilenet_v2"),
    "EfficientNetB0": ("efficientnetb0_final.keras", "none"),
}


def load_class_names() -> list:
    """models/class_names.json wins if present; otherwise the notebook's default list."""
    p = MODELS_DIR / "class_names.json"
    if p.exists():
        return json.loads(p.read_text())
    return list(DEFAULT_CLASSES)


class DiseasePredictor:
    """Lazy-loads Keras models once and runs inference."""

    def __init__(self):
        self.class_names = load_class_names()
        self._models = {}
        self._lock = threading.Lock()

    # ---------- discovery ----------
    def available_models(self) -> list:
        return [n for n, (f, _) in MODEL_REGISTRY.items() if (MODELS_DIR / f).exists()]

    def preprocess_mode(self, name: str) -> str:
        return MODEL_REGISTRY[name][1]

    # ---------- loading ----------
    def _get_model(self, name: str):
        if name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{name}'.")
        with self._lock:
            if name not in self._models:
                path = MODELS_DIR / MODEL_REGISTRY[name][0]
                if not path.exists():
                    raise FileNotFoundError(f"Model file not found: {path.name}. Put it in the models/ folder.")
                import tensorflow as tf  # imported lazily so the app starts fast
                model = tf.keras.models.load_model(path, compile=False)
                n_out = model.output_shape[-1]
                if n_out != len(self.class_names):
                    raise ValueError(
                        f"{name} outputs {n_out} classes but {len(self.class_names)} class names are loaded. "
                        "Copy your class_names.json into models/.")
                self._models[name] = model
            return self._models[name]

    # ---------- inference ----------
    def predict_probs(self, name: str, batch: np.ndarray) -> np.ndarray:
        probs = self._get_model(name).predict(batch, verbose=0)[0].astype(float)
        if not np.isclose(probs.sum(), 1.0, atol=1e-2):  # model returned logits
            e = np.exp(probs - probs.max())
            probs = e / e.sum()
        return probs

    def top_k(self, probs: np.ndarray, k: int = 5) -> list:
        idx = np.argsort(probs)[::-1][:k]
        return [{"label": self.class_names[i], "prob": float(probs[i])} for i in idx]
