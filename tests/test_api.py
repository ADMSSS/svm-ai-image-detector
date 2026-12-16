"""Integration tests for SVM training pipeline and FastAPI REST endpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import PROJECT_ROOT, create_app
from ml.svm_pipeline import TrainingConfig, run_svm_training_pipeline
from ml.train_local_demo import seed_demo_dataset


def _encode_png_bytes(seed: int = 12) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_api_graceful_errors_when_model_missing(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "missing.db",
        models_dir=tmp_path / "models",
        static_dir=tmp_path / "static",
        templates_dir=PROJECT_ROOT / "templates",
    )

    with TestClient(app) as client:
        # Dashboard HTML loads cleanly with security headers
        resp_home = client.get("/")
        assert resp_home.status_code == 200
        assert "SVM Image Detector" in resp_home.text
        assert resp_home.headers.get("x-content-type-options") == "nosniff"
        assert resp_home.headers.get("x-frame-options") == "DENY"

        # Metrics endpoint returns informative guidance when metrics.json is absent
        resp_metrics = client.get("/api/metrics")
        assert resp_metrics.status_code == 200
        body_m = resp_metrics.json()
        assert body_m["model_ready"] is False
        assert body_m["metrics_ready"] is False
        assert "train_local_demo.py" in body_m["message"]

        # Predict returns HTTP 503 with helpful instructions
        resp_pred = client.post(
            "/api/predict",
            files={"file": ("sample.png", _encode_png_bytes(), "image/png")},
        )
        assert resp_pred.status_code == 503
        assert "joblib" in resp_pred.json()["detail"].lower()


def test_full_training_pipeline_and_api_lifecycle(tmp_path: Path) -> None:
    # 1. Seed tiny local dataset & run the complete 7-step SVM pipeline
    ai_dir = tmp_path / "mini" / "ai"
    real_dir = tmp_path / "mini" / "real"
    models_dir = tmp_path / "models"
    static_dir = tmp_path / "static"
    eval_dir = static_dir / "eval"

    seed_demo_dataset(ai_dir, real_dir, count_per_class=16, seed=42)
    metrics = run_svm_training_pipeline(
        TrainingConfig(
            ai_dir=ai_dir,
            real_dir=real_dir,
            models_dir=models_dir,
            eval_dir=eval_dir,
            max_samples_per_class=16,
            random_state=42,
            cv_folds=3,
            training_mode="local_demo",
        ),
        verbose=False,
    )

    assert (models_dir / "svm_model.joblib").is_file()
    assert (models_dir / "scaler.joblib").is_file()
    assert (models_dir / "metrics.json").is_file()
    assert (eval_dir / "confusion_matrix.png").is_file()
    assert (eval_dir / "kernel_comparison.png").is_file()
    assert (eval_dir / "c_tuning.png").is_file()
    assert len(metrics["experiment_table"]) == 12  # 3 scenarios x 4 kernels
    assert metrics["total_support_vectors"] > 0

    # 2. Boot isolated FastAPI app against generated artifacts
    app = create_app(
        db_path=tmp_path / "app_test.db",
        models_dir=models_dir,
        static_dir=static_dir,
        templates_dir=PROJECT_ROOT / "templates",
    )

    with TestClient(app) as client:
        # Metrics endpoint now returns complete normalized metrics & plot URLs
        resp_m = client.get("/api/metrics")
        assert resp_m.status_code == 200
        payload_m = resp_m.json()
        assert payload_m["model_ready"] is True
        assert payload_m["metrics_ready"] is True
        assert payload_m["plots"]["confusion_matrix"]["exists"] is True
        assert payload_m["plots"]["kernel_comparison"]["exists"] is True
        assert payload_m["plots"]["c_tuning"]["exists"] is True

        # Reject invalid extension
        resp_bad_ext = client.post(
            "/api/predict",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert resp_bad_ext.status_code == 400

        # Reject corrupt image bytes
        resp_corrupt = client.post(
            "/api/predict",
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
        assert resp_corrupt.status_code == 400

        # Long filename preserves extension without false rejection
        ai_sample_bytes = (ai_dir / "demo_ai_001.png").read_bytes()
        long_name = ("midjourney_prompt_" * 10) + ".png"
        resp_long = client.post(
            "/api/predict",
            files={"file": (long_name, ai_sample_bytes, "image/png")},
        )
        assert resp_long.status_code == 200
        long_id = resp_long.json()["record"]["id"]
        assert client.delete(f"/api/history/{long_id}").status_code == 200

        # Valid image prediction succeeds & persists to SQLite
        resp_ok = client.post(
            "/api/predict",
            files={"file": ("demo_ai_001.png", ai_sample_bytes, "image/png")},
        )
        assert resp_ok.status_code == 200
        pred_json = resp_ok.json()
        assert pred_json["success"] is True
        assert pred_json["record"]["prediction"] in {"AI-Generated", "Real"}
        assert 0.0 <= pred_json["record"]["confidence"] <= 100.0
        assert len(pred_json["features"]) == 16
        assert pred_json["hyperplane"]["positive_class"] == "Real"
        assert pred_json["hyperplane"]["negative_class"] == "AI-Generated"

        # Generated FFT preview is servable over /static
        fft_url = pred_json["record"]["fft_image_path"]
        assert client.get(fft_url).status_code == 200

        # History endpoint lists the new record
        resp_hist = client.get("/api/history")
        assert resp_hist.status_code == 200
        hist_json = resp_hist.json()
        assert hist_json["summary"]["total"] == 1
        record_id = hist_json["items"][0]["id"]

        # Delete removes DB row and cleans up static files
        resp_del = client.delete(f"/api/history/{record_id}")
        assert resp_del.status_code == 200
        assert resp_del.json()["deleted_id"] == record_id

        # Second delete returns 404
        assert client.delete(f"/api/history/{record_id}").status_code == 404
        assert client.get("/api/history").json()["summary"]["total"] == 0


def test_training_from_dataframe_matches_full_pipeline(tmp_path: Path) -> None:
    import pandas as pd
    from ml.feature_extractor import FEATURE_NAMES
    from ml.svm_pipeline import run_svm_training_from_dataframe

    rng = np.random.default_rng(7)
    ai_feats = rng.normal(loc=-1.0, scale=0.6, size=(20, len(FEATURE_NAMES)))
    real_feats = rng.normal(loc=1.0, scale=0.6, size=(20, len(FEATURE_NAMES)))
    df = pd.DataFrame(np.vstack([ai_feats, real_feats]), columns=list(FEATURE_NAMES))
    df["Label"] = ["AI-Generated"] * 20 + ["Real"] * 20

    summary = run_svm_training_from_dataframe(
        df,
        models_dir=tmp_path / "models",
        eval_dir=tmp_path / "eval",
        cv_folds=3,
        n_jobs=1,
        training_mode="kaggle",
        verbose=False,
    )
    assert summary["training_mode"] == "kaggle"
    assert summary["dataset_summary"]["total_samples"] == 40
    assert (tmp_path / "models" / "svm_model.joblib").is_file()
    assert (tmp_path / "models" / "scaler.joblib").is_file()
    assert (tmp_path / "eval" / "c_tuning.png").is_file()
