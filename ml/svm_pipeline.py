"""Core 7-step SVM training, kernel comparison, GridSearchCV tuning, and export pipeline.

Follows the exact SVM modeling sequence without data leakage:
1. Read & understand dataset (balanced sampling -> DataFrame, info, describe, unique, value_counts)
2. Split independent features (X) and dependent target (y)
3. Train-test split BEFORE scaling across 3 scenarios (80:20, 70:30, 60:40)
4. Feature scaling via StandardScaler (fit_transform on X_train only, transform on X_test)
5. Train & compare 4 SVM kernels (linear, poly, rbf, sigmoid) across all 3 split scenarios
6. Hyperparameter tuning via GridSearchCV (C, kernel, gamma, degree) with in-fold scaling
7. Evaluate best model, export joblib artifacts, metrics.json, and evaluation plots
"""

from __future__ import annotations

import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.eval_plots import plot_c_tuning, plot_confusion_matrix, plot_kernel_comparison
from ml.feature_extractor import ALLOWED_IMAGE_EXTENSIONS, FEATURE_NAMES, extract_features

SPLIT_SCENARIOS: Tuple[Tuple[str, float], ...] = (
    ("Skenario 1 (80%:20%)", 0.20),
    ("Skenario 2 (70%:30%)", 0.30),
    ("Skenario 3 (60%:40%)", 0.40),
)
KERNELS: Tuple[str, ...] = ("linear", "poly", "rbf", "sigmoid")
C_CANDIDATES: Tuple[float, ...] = (0.1, 1.0, 10.0)


@dataclass(frozen=True)
class TrainingConfig:
    ai_dir: Path
    real_dir: Path
    models_dir: Path
    eval_dir: Path
    max_samples_per_class: int = 2000
    random_state: int = 42
    cv_folds: int = 5
    n_jobs: int = 1
    training_mode: str = "kaggle"


def collect_image_files(directory: Path) -> List[Path]:
    """Recursively collect valid image files from a directory in deterministic sorted order."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Direktori dataset tidak ditemukan: {directory}")
    files = [
        p
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    ]
    return files


def build_feature_dataframe(
    ai_dir: Path,
    real_dir: Path,
    max_samples_per_class: int,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[Path]]:
    """Step 1: Balanced sampling from AI & Real folders and extraction into a DataFrame."""
    ai_files = collect_image_files(ai_dir)
    real_files = collect_image_files(real_dir)

    if not ai_files or not real_files:
        raise ValueError(
            f"Dataset kosong. Ditemukan {len(ai_files)} gambar AI di '{ai_dir}' "
            f"dan {len(real_files)} gambar Real di '{real_dir}'."
        )

    rng = random.Random(random_state)
    target_count = min(max_samples_per_class, len(ai_files), len(real_files))
    ai_sample = rng.sample(ai_files, target_count)
    real_sample = rng.sample(real_files, target_count)

    rows: List[np.ndarray] = []
    labels: List[str] = []
    sampled_paths: List[Path] = []

    for label, paths in (("AI-Generated", ai_sample), ("Real", real_sample)):
        for img_path in paths:
            feat = extract_features(img_path)
            if feat is not None and np.all(np.isfinite(feat)):
                rows.append(feat)
                labels.append(label)
                sampled_paths.append(img_path)

    if len(rows) < 10:
        raise ValueError(f"Jumlah gambar valid terlalu sedikit ({len(rows)}). Minimal 10 gambar valid.")

    df = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    df["Label"] = labels
    min_per_class = int(df["Label"].value_counts().min())
    if min_per_class < 5:
        raise ValueError(
            f"Jumlah gambar valid per kelas terlalu sedikit ({min_per_class}). Minimal 5 gambar valid per kelas."
        )
    return df, sampled_paths


def split_and_scale_scenarios(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Steps 3 & 4: Split BEFORE scaling across 3 ratios, then fit StandardScaler on train only."""
    scenarios: Dict[str, Dict[str, Any]] = {}
    for name, test_size in SPLIT_SCENARIOS:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        scenarios[name] = {
            "test_size": test_size,
            "X_train_raw": X_train,
            "X_test_raw": X_test,
            "X_train_sc": X_train_sc,
            "X_test_sc": X_test_sc,
            "y_train": y_train,
            "y_test": y_test,
            "scaler": scaler,
        }
    return scenarios


def compare_four_kernels(
    scenarios: Dict[str, Dict[str, Any]],
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """Step 5: Train and evaluate all 4 SVM kernels across the 3 train-test split scenarios."""
    experiment_rows: List[Dict[str, Any]] = []
    for scenario_name, bundle in scenarios.items():
        X_tr = bundle["X_train_sc"]
        X_te = bundle["X_test_sc"]
        y_tr = bundle["y_train"]
        y_te = bundle["y_test"]

        for kernel in KERNELS:
            model = SVC(kernel=kernel, C=1.0, gamma="scale", degree=3, random_state=random_state)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
            experiment_rows.append(
                {
                    "Skenario Split": scenario_name,
                    "Kernel SVM": kernel.upper(),
                    "Akurasi": round(float(accuracy_score(y_te, y_pred)), 4),
                    "Precision": round(float(report["weighted avg"]["precision"]), 4),
                    "Recall": round(float(report["weighted avg"]["recall"]), 4),
                    "F1-Score": round(float(report["weighted avg"]["f1-score"]), 4),
                    "Jumlah Support Vectors": int(np.sum(model.n_support_)),
                }
            )
    return experiment_rows


def _build_param_grid() -> List[Dict[str, Any]]:
    """Build conditional GridSearchCV parameter grid avoiding redundant degree/gamma combos."""
    return [
        {"svc__kernel": ["linear"], "svc__C": list(C_CANDIDATES)},
        {"svc__kernel": ["rbf"], "svc__C": list(C_CANDIDATES), "svc__gamma": ["scale", "auto"]},
        {
            "svc__kernel": ["poly"],
            "svc__C": list(C_CANDIDATES),
            "svc__gamma": ["scale", "auto"],
            "svc__degree": [2, 3],
        },
        {"svc__kernel": ["sigmoid"], "svc__C": list(C_CANDIDATES), "svc__gamma": ["scale", "auto"]},
    ]


def _compute_c_tuning_summary(
    grid_cv: GridSearchCV,
    X_train_sc: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> List[Dict[str, Any]]:
    """Aggregate best CV accuracy and Support Vector count per (Kernel, C) combination."""
    results_df = pd.DataFrame(grid_cv.cv_results_)
    c_rows: List[Dict[str, Any]] = []

    for kernel in KERNELS:
        for c_val in C_CANDIDATES:
            subset = results_df[
                (results_df["param_svc__kernel"] == kernel)
                & (results_df["param_svc__C"] == c_val)
            ]
            if not subset.empty:
                best_row = subset.loc[subset["mean_test_score"].idxmax()]
                best_cv_acc = float(best_row["mean_test_score"])
                probe_gamma = best_row.get("param_svc__gamma", "scale")
                probe_degree = best_row.get("param_svc__degree", 3)
                if pd.isna(probe_gamma):
                    probe_gamma = "scale"
                probe_degree = 3 if pd.isna(probe_degree) else int(probe_degree)
            else:
                best_cv_acc = 0.0
                probe_gamma = "scale"
                probe_degree = 3

            probe_model = SVC(
                kernel=kernel,
                C=c_val,
                gamma=probe_gamma,
                degree=probe_degree,
                random_state=random_state,
            )
            probe_model.fit(X_train_sc, y_train)
            c_rows.append(
                {
                    "Kernel": kernel.upper(),
                    "C": float(c_val),
                    "CV_Accuracy": round(best_cv_acc, 4),
                    "Support_Vectors": int(np.sum(probe_model.n_support_)),
                }
            )
    return c_rows


def _atomic_joblib_dump(obj: Any, target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _atomic_json_dump(payload: Dict[str, Any], target_path: Path) -> None:
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=4, ensure_ascii=False)
    os.replace(tmp_path, target_path)


def _strip_svc_prefix(params: Dict[str, Any]) -> Dict[str, Any]:
    """Remove Pipeline step prefix 'svc__' from GridSearchCV best_params_."""
    return {key.replace("svc__", ""): val for key, val in params.items()}


def run_svm_training_from_dataframe(
    df: pd.DataFrame,
    *,
    models_dir: Path,
    eval_dir: Path,
    random_state: int = 42,
    cv_folds: int = 5,
    n_jobs: int = 1,
    training_mode: str = "kaggle",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run Steps 2-7 directly from an already extracted 16-feature DataFrame (e.g. kaggle_features.csv)."""
    start_time = time.perf_counter()
    missing_cols = [c for c in list(FEATURE_NAMES) + ["Label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan di DataFrame fitur: {missing_cols}")

    clean_df = df[list(FEATURE_NAMES) + ["Label"]].dropna().copy()
    class_counts = {str(k): int(v) for k, v in clean_df["Label"].value_counts().items()}
    if verbose:
        print(f"Total sampel valid : {len(clean_df)} gambar ({len(FEATURE_NAMES)} fitur numerik)")
        print(f"Kelas unik         : {pd.unique(clean_df['Label']).tolist()}")
        print(f"Distribusi kelas   : {class_counts}")

    # Step 2: Split X and y
    if verbose:
        print("\nSTEP 2: SPLIT INDEPENDENT (X) & DEPENDENT (y)")
    X = clean_df[list(FEATURE_NAMES)].values.astype(np.float64)
    y = clean_df["Label"].values

    # Steps 3 & 4: Train-test split BEFORE scaling + StandardScaler per scenario
    if verbose:
        print("STEPS 3 & 4: TRAIN-TEST SPLIT (80:20, 70:30, 60:40) + STANDARDSCALER (NO LEAKAGE)")
    scenarios = split_and_scale_scenarios(X, y, random_state=random_state)

    # Step 5: Compare 4 kernels across all 3 scenarios
    if verbose:
        print("STEP 5: COMPARE 4 SVM KERNELS (Linear, Poly, RBF, Sigmoid) ACROSS 3 SPLITS")
    experiment_table = compare_four_kernels(scenarios, random_state=random_state)

    # Step 6: GridSearchCV hyperparameter tuning with in-fold scaling Pipeline (zero leakage)
    primary_name = SPLIT_SCENARIOS[0][0]
    primary = scenarios[primary_name]
    min_class_train = int(pd.Series(primary["y_train"]).value_counts().min())
    effective_cv = max(2, min(cv_folds, min_class_train))

    if verbose:
        print(f"STEP 6: HYPERPARAMETER TUNING (GridSearchCV, {effective_cv}-Fold Stratified CV)")

    # Use probability=False inside GridSearchCV (scoring='accuracy' does not use predict_proba),
    # then refit the winning model once with probability=True (~5x faster, identical accuracy).
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(random_state=random_state)),
        ]
    )
    cv_splitter = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=_build_param_grid(),
        cv=cv_splitter,
        scoring="accuracy",
        n_jobs=n_jobs,
        refit=False,
    )
    grid.fit(primary["X_train_raw"], primary["y_train"])

    best_params = _strip_svc_prefix(grid.best_params_)
    best_scaler = StandardScaler()
    X_train_best_sc = best_scaler.fit_transform(primary["X_train_raw"])
    best_svm = SVC(probability=True, random_state=random_state, **best_params)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        best_svm.fit(X_train_best_sc, primary["y_train"])

    c_tuning_rows = _compute_c_tuning_summary(
        grid_cv=grid,
        X_train_sc=primary["X_train_sc"],
        y_train=primary["y_train"],
        random_state=random_state,
    )

    # Step 7: Evaluate on held-out test set & export artifacts
    if verbose:
        print("STEP 7: EVALUATE BEST MODEL & EXPORT ARTIFACTS + PLOTS")

    X_test_best_sc = best_scaler.transform(primary["X_test_raw"])
    y_test_best = primary["y_test"]
    y_pred_best = best_svm.predict(X_test_best_sc)

    acc_best = float(accuracy_score(y_test_best, y_pred_best))
    report_dict = classification_report(y_test_best, y_pred_best, output_dict=True, zero_division=0)
    class_labels = [str(c) for c in best_svm.classes_.tolist()]
    cm_matrix = confusion_matrix(y_test_best, y_pred_best, labels=class_labels)

    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    plot_kernel_comparison(experiment_table, eval_dir / "kernel_comparison.png")
    plot_c_tuning(c_tuning_rows, eval_dir / "c_tuning.png")
    plot_confusion_matrix(
        y_true=y_test_best,
        y_pred=y_pred_best,
        class_labels=class_labels,
        kernel_name=str(best_params.get("kernel", "rbf")),
        c_value=float(best_params.get("C", 1.0)),
        output_path=eval_dir / "confusion_matrix.png",
    )

    _atomic_joblib_dump(best_svm, models_dir / "svm_model.joblib")
    _atomic_joblib_dump(best_scaler, models_dir / "scaler.joblib")

    n_support_list = [int(n) for n in best_svm.n_support_.tolist()]
    sv_by_class = {cls: cnt for cls, cnt in zip(class_labels, n_support_list)}
    total_sv = int(sum(n_support_list))
    train_size = int(len(primary["y_train"]))
    duration_sec = round(time.perf_counter() - start_time, 2)

    metrics_summary: Dict[str, Any] = {
        "best_params": {
            "kernel": str(best_params.get("kernel", "rbf")),
            "C": float(best_params.get("C", 1.0)),
            "gamma": best_params.get("gamma", "scale"),
            "degree": int(best_params.get("degree", 3)),
        },
        "cv_best_score": round(float(grid.best_score_), 4),
        "cv_folds": effective_cv,
        "accuracy": round(acc_best, 4),
        "precision": round(float(report_dict["weighted avg"]["precision"]), 4),
        "recall": round(float(report_dict["weighted avg"]["recall"]), 4),
        "f1_score": round(float(report_dict["weighted avg"]["f1-score"]), 4),
        "classes": class_labels,
        "n_support_vectors": n_support_list,
        "support_vectors_by_class": sv_by_class,
        "total_support_vectors": total_sv,
        "support_vector_ratio": round(total_sv / train_size, 4) if train_size > 0 else 0.0,
        "confusion_matrix": cm_matrix.tolist(),
        "per_class_metrics": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]), 4),
                "recall": round(float(report_dict[cls]["recall"]), 4),
                "f1_score": round(float(report_dict[cls]["f1-score"]), 4),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in class_labels
            if cls in report_dict
        },
        "experiment_table": experiment_table,
        "c_tuning": c_tuning_rows,
        "dataset_summary": {
            "total_samples": int(len(clean_df)),
            "train_samples_primary": train_size,
            "test_samples_primary": int(len(y_test_best)),
            "num_features": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "class_distribution": class_counts,
            "primary_split": primary_name,
        },
        "training_mode": training_mode,
        "training_duration_sec": duration_sec,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    _atomic_json_dump(metrics_summary, models_dir / "metrics.json")

    if verbose:
        print(f"\nBest Params          : {metrics_summary['best_params']}")
        print(f"CV Accuracy ({effective_cv}-fold) : {metrics_summary['cv_best_score']:.4f}")
        print(f"Test Accuracy (80:20): {metrics_summary['accuracy']:.4f}")
        print(f"Precision / Recall / F1: {metrics_summary['precision']:.4f} / {metrics_summary['recall']:.4f} / {metrics_summary['f1_score']:.4f}")
        print(f"Support Vectors      : {sv_by_class} (Total: {total_sv}/{train_size} = {metrics_summary['support_vector_ratio']*100:.1f}%)")
        if len(primary["X_test_raw"]) > 0:
            sample_feat = primary["X_test_raw"][0].reshape(1, -1)
            sample_sc = best_scaler.transform(sample_feat)
            sample_pred = best_svm.predict(sample_sc)[0]
            sample_probs = best_svm.predict_proba(sample_sc)[0]
            pred_idx = list(best_svm.classes_).index(sample_pred)
            sample_prob = float(sample_probs[pred_idx] * 100.0)
            sample_score = float(best_svm.decision_function(sample_sc)[0])
            print(
                f"Sample Test Check    : actual={y_test_best[0]} -> pred={sample_pred} "
                f"({sample_prob:.2f}%, f(x)={sample_score:+.4f})"
            )
        print(f"Selesai dalam {duration_sec:.2f}s. Artefak disimpan ke '{models_dir}' dan '{eval_dir}'.")

    return metrics_summary


def run_svm_training_pipeline(config: TrainingConfig, verbose: bool = True) -> Dict[str, Any]:
    """Execute the full 7-step SVM workflow from image folders, saving plots and joblib/json artifacts."""
    if verbose:
        print("=" * 68)
        print("STEP 1: READ & UNDERSTAND DATASET (Balanced Sampling -> DataFrame)")
        print("=" * 68)
    df, _sampled_paths = build_feature_dataframe(
        ai_dir=config.ai_dir,
        real_dir=config.real_dir,
        max_samples_per_class=config.max_samples_per_class,
        random_state=config.random_state,
    )
    return run_svm_training_from_dataframe(
        df,
        models_dir=config.models_dir,
        eval_dir=config.eval_dir,
        random_state=config.random_state,
        cv_folds=config.cv_folds,
        n_jobs=config.n_jobs,
        training_mode=config.training_mode,
        verbose=verbose,
    )
