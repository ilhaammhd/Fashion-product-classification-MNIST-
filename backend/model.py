import logging
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from backend.labels import CLASS_LABELS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "fashion_mnist_cnn.h5"


class FashionClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Run `python model_training/train.py` first."
            )

        logger.info("Loading model from %s", self.model_path)
        self.model = load_model(self.model_path)

    def predict(self, image_array: np.ndarray) -> tuple[str, float, np.ndarray]:
        if self.model is None:
            self.load()

        batch_probabilities = self.model.predict(image_array, verbose=0)
        probabilities = np.mean(batch_probabilities, axis=0)
        predicted_index = int(np.argmax(probabilities))
        predicted_label = CLASS_LABELS[predicted_index]
        confidence = float(probabilities[predicted_index])

        logger.info("Prediction=%s confidence=%.4f", predicted_label, confidence)
        return predicted_label, confidence, probabilities


classifier = FashionClassifier()
