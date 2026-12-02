"""Holds the trained model in memory and turns audio into predictions.

The model is loaded once, when the server starts (see ``server.lifespan``), and
the same instance answers every request. Prediction only reads the model, so
concurrent requests can share it safely.

Every request goes through the same functions as the training data, otherwise
the model sees features it was never trained on:

    mono 16 kHz signal -> exactly 10 s (stretch / truncate) -> peak normalization
    -> LFCC -> mean and std per coefficient -> model.predict (scales inside predict)
"""
import time
from io import BytesIO

import numpy as np
import soundfile as sf

from audio_pipeline import compute_feature
from backend.utils.validation import decode
from config import DURATION, DURATION_TOLERANCE, LABEL_TO_INT, MODEL_FOLDER, SAMPLE_RATE
from data_loader import PROJECT_ROOT
from feature_extraction import summarize_features
from model import Model, load_model
from preprocessing import _duration_standardization_one, normalize

LABELS = {number: name for name, number in LABEL_TO_INT.items()}


class ClassifierService:
    """A trained model plus the preprocessing it was trained with.

    Args:
        model: Trained model that predicts the numbers in ``config.LABEL_TO_INT``.
        feature: Feature the model was trained on: "mfcc", "lfcc" or "cqcc".
    """

    def __init__(self, model: Model, feature: str):
        self.model = model
        self.feature = feature

    @classmethod
    def from_file(cls, file: str, feature: str) -> "ClassifierService":
        """Load ``models/<file>.pkl``, saved with `model.save_model`."""
        folder = PROJECT_ROOT / MODEL_FOLDER
        path = folder / f"{file}.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}. Train it with experiments.ipynb first.")
        return cls(load_model(file, folder), feature)

    def preprocess(self, signal: np.ndarray) -> np.ndarray:
        """Fix the duration, then peak-normalize, like `audio_pipeline.load_prepared`."""
        record, status = _duration_standardization_one(
            {"signal": signal},
            int(SAMPLE_RATE * DURATION),
            int(SAMPLE_RATE * DURATION_TOLERANCE),
            SAMPLE_RATE,
            DURATION,
        )
        if status == "dropped":
            raise ValueError("The signal is too short")
        return normalize(record["signal"])

    def extract(self, signal: np.ndarray) -> np.ndarray:
        """The feature vector of one mono signal at ``SAMPLE_RATE``."""
        return summarize_features(compute_feature(self.preprocess(signal), self.feature))

    def predict(self, signal: np.ndarray) -> dict:
        """Classify one mono signal at ``SAMPLE_RATE``.

        Raises:
            ValueError: If the signal is too short or its features are not finite.
        """
        start = time.perf_counter()

        features = self.extract(signal)
        if not np.isfinite(features).all():
            raise ValueError("The features are not finite")
        label = LABELS[int(self.model.predict(features[np.newaxis, :])[0])]

        return {
            "label": label,
            "analysed_seconds": DURATION,
            "processing_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def warm_up(self) -> None:
        """Classify a recording of noise once, at startup.

        It is resampled and stretched, so every step runs: the first real request
        does not wait for librosa to fill its caches or write them to disk, and a
        model that does not fit the feature is noticed right away.
        """
        rate = 44_100
        noise = np.random.default_rng(0).uniform(-0.5, 0.5, int(rate * (DURATION - DURATION_TOLERANCE / 2)))
        recording = BytesIO()
        sf.write(recording, noise, rate, format="WAV")
        self.predict(decode(recording.getvalue()))
