"""Serialisable model bundle: classifier pipeline + the metadata needed to serve it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass
class ModelBundle:
    pipeline: Pipeline
    feature_names: list[str]
    baseline: dict[str, dict[str, float]]      # per-sensor mean/std of healthy training data
    metrics: dict = field(default_factory=dict)
    version: str = "dev"

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """P(failure within 24 h) for a (n, n_features) matrix."""
        frame = pd.DataFrame(features, columns=self.feature_names)
        return self.pipeline.predict_proba(frame)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        # joblib uses pickle: only load model files produced by your own training job.
        bundle = joblib.load(path)
        bundle.pipeline.named_steps["model"].set_params(n_jobs=1)  # single-row calls: threads only add overhead
        return bundle
