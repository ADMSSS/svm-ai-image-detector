"""Export trained scikit-learn SVC + StandardScaler artifacts to portable JSON for GitHub Pages.

Allows the static GitHub Pages dashboard (`docs/`) to execute the exact same
16-feature RBF/Linear/Poly/Sigmoid SVM decision function and Platt scaling
directly in the browser with zero backend server required.

Usage:
    python -m ml.export_web_model
"""

from __future__ import annotations

import json
import math
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from ml.feature_extractor import FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
EVAL_DIR = PROJECT_ROOT / "static" / "eval"
CSS_DIR = PROJECT_ROOT / "static" / "css"
DOCS_DIR = PROJECT_ROOT / "docs"


def _round_list(values: np.ndarray, decimals: int = 6) -> List[Any]:
    return np.round(values, decimals).tolist()


def _predict_from_exported(payload: Dict[str, Any], raw_x: np.ndarray) -> tuple[float, float, float]:
    """Reference implementation of the exact browser JS inference math."""
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    z = (raw_x - mean) / scale

    sv = np.asarray(payload["support_vectors"], dtype=np.float64)
    dual = np.asarray(payload["dual_coef"], dtype=np.float64)
    kernel = str(payload["kernel"]).lower()
    gamma = float(payload["gamma"])
    coef0 = float(payload["coef0"])
    degree = int(payload["degree"])
    intercept = float(payload["intercept"])

    if kernel == "rbf":
        diff = sv - z
        k_vals = np.exp(-gamma * np.sum(diff * diff, axis=1))
    elif kernel == "linear":
        k_vals = sv @ z
    elif kernel == "poly":
        k_vals = (gamma * (sv @ z) + coef0) ** degree
    elif kernel == "sigmoid":
        k_vals = np.tanh(gamma * (sv @ z) + coef0)
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")

    decision = float(np.dot(dual, k_vals) + intercept)

    # Exact LIBSVM binary Platt scaling formula
    prob_a = float(payload["probA"])
    prob_b = float(payload["probB"])
    f_ap_b = (-decision) * prob_a + prob_b
    if f_ap_b >= 0:
        exp_val = math.exp(-f_ap_b)
        p_neg = exp_val / (1.0 + exp_val)
    else:
        p_neg = 1.0 / (1.0 + math.exp(f_ap_b))
    p_pos = 1.0 - p_neg
    return decision, p_neg, p_pos


def export_to_docs(
    models_dir: Path = MODELS_DIR,
    eval_dir: Path = EVAL_DIR,
    docs_dir: Path = DOCS_DIR,
) -> Path:
    """Export SVM weights JSON, metrics.json, evaluation plots, and CSS into docs/."""
    model_path = models_dir / "svm_model.joblib"
    scaler_path = models_dir / "scaler.joblib"
    metrics_path = models_dir / "metrics.json"

    if not (model_path.is_file() and scaler_path.is_file() and metrics_path.is_file()):
        raise FileNotFoundError(
            "Model artifacts missing in models/. Train the model first before exporting for GitHub Pages."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        prob_a = float(np.ravel(getattr(model, "probA_", [-1.0]))[0])
        prob_b = float(np.ravel(getattr(model, "probB_", [0.0]))[0])

    gamma_val = float(getattr(model, "_gamma", 1.0 / len(FEATURE_NAMES)))
    payload: Dict[str, Any] = {
        "format_version": "1.0",
        "kernel": str(model.kernel),
        "C": float(model.C),
        "gamma": round(gamma_val, 8),
        "degree": int(getattr(model, "degree", 3)),
        "coef0": float(getattr(model, "coef0", 0.0)),
        "intercept": round(float(np.ravel(model.intercept_)[0]), 8),
        "classes": [str(c) for c in list(model.classes_)],
        "n_support": [int(n) for n in list(model.n_support_)],
        "probA": round(prob_a, 8),
        "probB": round(prob_b, 8),
        "feature_names": list(FEATURE_NAMES),
        "scaler_mean": _round_list(scaler.mean_, 6),
        "scaler_scale": _round_list(scaler.scale_, 6),
        "dual_coef": _round_list(np.ravel(model.dual_coef_), 6),
        "support_vectors": _round_list(model.support_vectors_, 6),
    }

    # Verify numerical fidelity against scikit-learn on real samples
    csv_path = models_dir / "kaggle_features.csv"
    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        sample_x = df[list(FEATURE_NAMES)].iloc[:20].values.astype(np.float64)
    else:
        rng = np.random.default_rng(42)
        sample_x = rng.normal(size=(10, len(FEATURE_NAMES)))

    max_f_err = 0.0
    max_p_err = 0.0
    for row in sample_x:
        z_sk = scaler.transform(row.reshape(1, -1))
        f_sk = float(np.ravel(model.decision_function(z_sk))[0])
        p_sk = np.ravel(model.predict_proba(z_sk))
        f_js, p_neg_js, p_pos_js = _predict_from_exported(payload, row)
        max_f_err = max(max_f_err, abs(f_sk - f_js))
        max_p_err = max(max_p_err, abs(float(p_sk[0]) - p_neg_js), abs(float(p_sk[1]) - p_pos_js))

    if max_f_err > 1e-3 or max_p_err > 5e-3:
        raise RuntimeError(
            f"Exported SVM fidelity check failed: max_f_err={max_f_err:.6f}, max_p_err={max_p_err:.6f}"
        )

    data_dir = docs_dir / "data"
    out_eval_dir = docs_dir / "eval"
    out_css_dir = docs_dir / "css"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    out_css_dir.mkdir(parents=True, exist_ok=True)

    weights_out = data_dir / "svm_weights.json"
    weights_out.write_text(
        json.dumps(payload, separators=(",", ":")),
        encoding="utf-8",
    )
    shutil.copy2(metrics_path, data_dir / "metrics.json")

    for plot_name in ("confusion_matrix.png", "kernel_comparison.png", "c_tuning.png"):
        src = eval_dir / plot_name
        if src.is_file():
            shutil.copy2(src, out_eval_dir / plot_name)

    for css_name in ("offline-fallback.css", "taste-theme.css"):
        css_src = CSS_DIR / css_name
        if css_src.is_file():
            shutil.copy2(css_src, out_css_dir / css_name)

    print(
        f"WEB_EXPORT_OK | weights={weights_out.stat().st_size:,} bytes | "
        f"max_f_err={max_f_err:.2e} | max_p_err={max_p_err:.2e}"
    )
    return weights_out


if __name__ == "__main__":
    export_to_docs()
