"""Thread-safe, mtime-aware loader for SVM model, StandardScaler, and metrics artifacts."""

from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass

logger = logging.getLogger("svm_ai_detector.model_store")
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from ml.feature_extractor import FEATURE_NAMES

EVAL_PLOT_FILES = {
    "confusion_matrix": "confusion_matrix.png",
    "kernel_comparison": "kernel_comparison.png",
    "c_tuning": "c_tuning.png",
}


class ModelNotReadyError(RuntimeError):
    """Raised when svm_model.joblib or scaler.joblib has not been trained or placed yet."""


class FeatureMismatchError(ValueError):
    """Raised when loaded scaler/model expects a different number of features."""


@dataclass(frozen=True)
class PredictionResult:
    prediction: str
    confidence: float
    decision_score: float
    positive_class: str
    negative_class: str
    margin_zone: str
    probabilities: Dict[str, float]


class ModelStore:
    """Loads and caches svm_model.joblib & scaler.joblib, auto-reloading when files update."""

    def __init__(self, models_dir: Path, eval_dir: Path) -> None:
        self._models_dir = Path(models_dir)
        self._eval_dir = Path(eval_dir)
        self._lock = threading.Lock()
        self._model: Any = None
        self._scaler: Any = None
        self._model_mtime: Optional[float] = None
        self._scaler_mtime: Optional[float] = None

    @property
    def model_path(self) -> Path:
        return self._models_dir / "svm_model.joblib"

    @property
    def scaler_path(self) -> Path:
        return self._models_dir / "scaler.joblib"

    @property
    def metrics_path(self) -> Path:
        return self._models_dir / "metrics.json"

    def status(self) -> Dict[str, bool]:
        return {
            "model_ready": self.model_path.is_file(),
            "scaler_ready": self.scaler_path.is_file(),
            "metrics_ready": self.metrics_path.is_file(),
        }

    def _load_artifacts(self) -> Tuple[Any, Any]:
        missing: List[str] = []
        if not self.model_path.is_file():
            missing.append("models/svm_model.joblib")
        if not self.scaler_path.is_file():
            missing.append("models/scaler.joblib")

        if missing:
            raise ModelNotReadyError(
                f"Artefak model belum tersedia ({', '.join(missing)}). "
                "Jalankan 'python ml/train_local_demo.py --seed-demo' untuk demo cepat, "
                "atau salin hasil export Kaggle Notebook ke folder models/."
            )

        with self._lock:
            cur_model_mtime = self.model_path.stat().st_mtime
            cur_scaler_mtime = self.scaler_path.stat().st_mtime

            if (
                self._model is None
                or self._scaler is None
                or self._model_mtime != cur_model_mtime
                or self._scaler_mtime != cur_scaler_mtime
            ):
                loaded_model = joblib.load(self.model_path)
                loaded_scaler = joblib.load(self.scaler_path)
                self._model = loaded_model
                self._scaler = loaded_scaler
                self._model_mtime = cur_model_mtime
                self._scaler_mtime = cur_scaler_mtime

            return self._model, self._scaler

    def predict(self, features: np.ndarray) -> PredictionResult:
        """Scale features using saved StandardScaler and classify with saved SVC."""
        model, scaler = self._load_artifacts()

        vector = np.asarray(features, dtype=np.float64).reshape(1, -1)
        if not np.all(np.isfinite(vector)):
            raise ValueError("Vektor fitur mengandung nilai tidak terhingga (NaN/Inf).")

        expected_scaler_dim = getattr(scaler, "n_features_in_", None)
        if expected_scaler_dim is not None and vector.shape[1] != int(expected_scaler_dim):
            raise FeatureMismatchError(
                f"Dimensi fitur tidak cocok: ekstraktor menghasilkan {vector.shape[1]} fitur, "
                f"tetapi scaler.joblib mengharapkan {expected_scaler_dim} fitur. "
                "Pastikan extract_features di Kaggle Notebook identik dengan ml/feature_extractor.py."
            )

        expected_model_dim = getattr(model, "n_features_in_", None)
        if expected_model_dim is not None and vector.shape[1] != int(expected_model_dim):
            raise FeatureMismatchError(
                f"Dimensi fitur tidak cocok: ekstraktor menghasilkan {vector.shape[1]} fitur, "
                f"tetapi svm_model.joblib mengharapkan {expected_model_dim} fitur."
            )

        scaled = scaler.transform(vector)
        prediction = str(model.predict(scaled)[0])

        raw_decision = model.decision_function(scaled)
        decision_score = float(np.ravel(raw_decision)[0])

        raw_classes = getattr(model, "classes_", ["AI-Generated", "Real"])
        classes = [str(c) for c in list(raw_classes)]
        negative_class = classes[0] if len(classes) >= 1 else "AI-Generated"
        positive_class = classes[1] if len(classes) >= 2 else "Real"

        probabilities: Dict[str, float] = {}
        if hasattr(model, "predict_proba"):
            try:
                probs = np.ravel(model.predict_proba(scaled))
                probabilities = {cls: round(float(p) * 100.0, 2) for cls, p in zip(classes, probs)}
                confidence = probabilities.get(prediction, round(float(np.max(probs)) * 100.0, 2))
            except Exception as exc:
                logger.warning("predict_proba failed, falling back to sigmoid margin confidence: %s", exc)
                confidence, probabilities = _sigmoid_fallback_confidence(
                    decision_score, negative_class, positive_class, prediction
                )
        else:
            confidence, probabilities = _sigmoid_fallback_confidence(
                decision_score, negative_class, positive_class, prediction
            )

        margin_zone = "inside_margin" if abs(decision_score) < 1.0 else "outside_margin"

        return PredictionResult(
            prediction=prediction,
            confidence=confidence,
            decision_score=round(decision_score, 6),
            positive_class=positive_class,
            negative_class=negative_class,
            margin_zone=margin_zone,
            probabilities=probabilities,
        )

    def load_metrics_payload(self) -> Dict[str, Any]:
        """Load metrics.json normalized to support both minimal Kaggle Sel 10 and full pipeline schemas."""
        artifact_status = self.status()
        plots: Dict[str, Dict[str, Any]] = {}
        for key, filename in EVAL_PLOT_FILES.items():
            plot_file = self._eval_dir / filename
            exists = plot_file.is_file()
            version_tag = int(plot_file.stat().st_mtime) if exists else 0
            plots[key] = {
                "exists": exists,
                "url": f"/static/eval/{filename}?v={version_tag}" if exists else None,
                "filename": filename,
            }

        if not artifact_status["metrics_ready"]:
            return {
                "success": True,
                **artifact_status,
                "plots": plots,
                "metrics": None,
                "message": (
                    "File models/metrics.json belum ditemukan. "
                    "Jalankan 'python ml/train_local_demo.py --seed-demo' atau salin metrics.json hasil Kaggle Notebook ke folder models/."
                ),
            }

        try:
            with open(self.metrics_path, "r", encoding="utf-8") as fp:
                raw = json.load(fp)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"File models/metrics.json rusak atau tidak valid: {exc}") from exc

        if not isinstance(raw, dict):
            raise ValueError("Struktur JSON models/metrics.json harus berupa object.")

        normalized = _normalize_metrics(raw)
        return {
            "success": True,
            **artifact_status,
            "plots": plots,
            "metrics": normalized,
            "message": None,
        }


def _sigmoid_fallback_confidence(
    decision_score: float,
    negative_class: str,
    positive_class: str,
    prediction: str,
) -> Tuple[float, Dict[str, float]]:
    """Convert raw decision_function score to pseudo-probability if probability=False."""
    clamped = max(-30.0, min(30.0, decision_score))
    prob_pos = 1.0 / (1.0 + math.exp(-clamped))
    prob_neg = 1.0 - prob_pos
    probs = {
        negative_class: round(prob_neg * 100.0, 2),
        positive_class: round(prob_pos * 100.0, 2),
    }
    return probs.get(prediction, round(max(prob_pos, prob_neg) * 100.0, 2)), probs


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_metrics(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize Kaggle Sel 10 minimal metrics.json and full pipeline metrics.json into one shape."""
    classes = raw.get("classes") or ["AI-Generated", "Real"]
    n_support = raw.get("n_support_vectors") or []
    total_sv = raw.get("total_support_vectors")
    if total_sv is None and isinstance(n_support, list):
        total_sv = int(sum(int(v) for v in n_support))

    sv_by_class = raw.get("support_vectors_by_class")
    if not sv_by_class and isinstance(n_support, list) and len(n_support) == len(classes):
        sv_by_class = {str(cls): int(cnt) for cls, cnt in zip(classes, n_support)}

    best_params = dict(raw.get("best_params") or {})
    dataset_summary = raw.get("dataset_summary") or {
        "num_features": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
    }

    return {
        "best_params": {
            "kernel": str(best_params.get("kernel", "-")),
            "C": best_params.get("C", "-"),
            "gamma": best_params.get("gamma", "scale"),
            "degree": best_params.get("degree", 3),
        },
        "cv_best_score": raw.get("cv_best_score"),
        "cv_folds": raw.get("cv_folds", 5),
        "accuracy": _safe_float(raw.get("accuracy"), 0.0),
        "precision": _safe_float(raw.get("precision"), 0.0),
        "recall": _safe_float(raw.get("recall"), 0.0),
        "f1_score": _safe_float(raw.get("f1_score"), 0.0),
        "classes": classes,
        "n_support_vectors": n_support,
        "support_vectors_by_class": sv_by_class or {},
        "total_support_vectors": int(total_sv or 0),
        "support_vector_ratio": raw.get("support_vector_ratio"),
        "confusion_matrix": raw.get("confusion_matrix"),
        "per_class_metrics": raw.get("per_class_metrics") or {},
        "experiment_table": raw.get("experiment_table") or [],
        "c_tuning": raw.get("c_tuning") or [],
        "dataset_summary": dataset_summary,
        "training_mode": raw.get("training_mode", "kaggle"),
        "training_duration_sec": raw.get("training_duration_sec"),
        "trained_at": raw.get("trained_at"),
    }
