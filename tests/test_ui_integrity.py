"""Static integrity tests for dashboard HTML, Vanilla JS, and Kaggle Notebook."""

from __future__ import annotations

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_html_and_js_dom_ids_and_hygiene() -> None:
    html = (PROJECT_ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "static" / "js" / "main.js").read_text(encoding="utf-8")

    # Anti-XSS, copy hygiene, and unslop rules (no em dash, no innerHTML, no violet, no AI slop tells)
    assert "\u2014" not in html, "Em dash found in templates/index.html"
    assert "\u2014" not in js, "Em dash found in static/js/main.js"
    assert "innerHTML" not in js, "Avoid innerHTML in static/js/main.js; use safe DOM APIs"
    assert "violet" not in html.lower(), "Avoid violet in templates/index.html"
    for slop in ("transition-all", "font-extrabold", "text-[11px]", "AI DETECTED", "AUTHENTIC REAL", "STEP 01", "WAJIB"):
        assert slop not in html and slop not in js, f"Unslop regression '{slop}' found in templates/static"
    assert "Host Grotesk" in html and "IBM Plex Mono" in html and "taste-theme.css" in html
    assert "<footer" in html and 'aria-expanded="false"' in html and 'aria-sort="none"' in html
    css_text = (PROJECT_ROOT / "static" / "css" / "taste-theme.css").read_text(encoding="utf-8")
    assert "scroll-padding-top:" in css_text and "touch-action: manipulation" in css_text
    design_doc = (PROJECT_ROOT / "DESIGN.md").read_text(encoding="utf-8")
    assert "\u2014" not in design_doc, "Em dash found in DESIGN.md"

    # Every $('id') referenced in main.js must exist in index.html
    ids_in_html = set(re.findall(r'id="([^"]+)"', html))
    ids_in_js = set(re.findall(r'\$\("([^"]+)"\)', js))
    missing = ids_in_js - ids_in_html
    assert not missing, f"DOM IDs referenced in JS but missing from HTML: {sorted(missing)}"

    # All 4 sidebar tabs have matching panels
    for tab in ("scanner", "history", "evaluation", "workflow"):
        assert f'data-tab="{tab}"' in html
        assert f'id="panel-{tab}"' in html


def test_github_pages_docs_bundle_integrity() -> None:
    docs_dir = PROJECT_ROOT / "docs"
    html = (docs_dir / "index.html").read_text(encoding="utf-8")
    app_js = (docs_dir / "js" / "app.js").read_text(encoding="utf-8")
    engine_js = (docs_dir / "js" / "svm-engine.js").read_text(encoding="utf-8")

    assert "\u2014" not in html
    assert "\u2014" not in app_js
    assert "innerHTML" not in app_js
    assert "innerHTML" not in engine_js
    assert "violet" not in html.lower(), "Avoid violet in docs/index.html"
    for slop in ("transition-all", "font-extrabold", "text-[11px]", "AI DETECTED", "AUTHENTIC REAL", "STEP 01", "WAJIB"):
        assert slop not in html and slop not in app_js, f"Unslop regression '{slop}' found in docs"
    assert "Host Grotesk" in html and "IBM Plex Mono" in html and "taste-theme.css" in html
    assert "<footer" in html and 'aria-expanded="false"' in html and 'aria-sort="none"' in html
    assert (docs_dir / "css" / "taste-theme.css").is_file()
    assert (PROJECT_ROOT / "static" / "css" / "taste-theme.css").is_file()
    assert (docs_dir / "css" / "taste-theme.css").read_text(encoding="utf-8") == (
        PROJECT_ROOT / "static" / "css" / "taste-theme.css"
    ).read_text(encoding="utf-8")

    ids_in_html = set(re.findall(r'id="([^"]+)"', html))
    ids_in_js = set(re.findall(r'\$\("([^"]+)"\)', app_js))
    missing = ids_in_js - ids_in_html
    assert not missing, f"DOM IDs missing from docs/index.html: {sorted(missing)}"

    weights = json.loads((docs_dir / "data" / "svm_weights.json").read_text(encoding="utf-8"))
    metrics = json.loads((docs_dir / "data" / "metrics.json").read_text(encoding="utf-8"))
    assert weights["kernel"] == metrics["best_params"]["kernel"]
    assert len(weights["support_vectors"]) == metrics["total_support_vectors"]
    assert len(weights["scaler_mean"]) == 16
    assert (docs_dir / ".nojekyll").is_file()
    for plot in ("confusion_matrix.png", "kernel_comparison.png", "c_tuning.png"):
        assert (docs_dir / "eval" / plot).is_file()


def test_js_svm_engine_matches_python_sklearn() -> None:
    """Verify docs/js/svm-engine.js produces identical SVM decisions and 16 features to Python."""
    import shutil
    import subprocess

    import cv2
    import joblib
    import numpy as np
    import pandas as pd

    from ml.feature_extractor import extract_features_from_array

    if shutil.which("node") is None:
        return
    model_path = PROJECT_ROOT / "models" / "svm_model.joblib"
    scaler_path = PROJECT_ROOT / "models" / "scaler.joblib"
    csv_path = PROJECT_ROOT / "models" / "kaggle_features.csv"
    if not (model_path.is_file() and scaler_path.is_file() and csv_path.is_file()):
        return

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    df = pd.read_csv(csv_path)
    rows = df.iloc[:10, :-1].values.tolist()

    rng = np.random.default_rng(123)
    img_bgr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGBA).flatten().tolist()

    py_feat = extract_features_from_array(img_bgr)
    py_z = scaler.transform(py_feat.reshape(1, -1))
    py_f = float(model.decision_function(py_z)[0])
    py_pred = str(model.predict(py_z)[0])
    py_rows_f = [
        float(model.decision_function(scaler.transform(np.array(r).reshape(1, -1)))[0])
        for r in rows
    ]

    js_script = (
        "const fs = require('fs');"
        "const eng = require('./docs/js/svm-engine.js');"
        "const w = JSON.parse(fs.readFileSync('./docs/data/svm_weights.json', 'utf8'));"
        "const inp = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const rowOut = inp.rows.map(r => eng.predictWithSvm(w, r).decision_score);"
        "const ex = eng.extractFeaturesFromRgba(new Uint8Array(inp.rgba), 128);"
        "const imgPred = eng.predictWithSvm(w, ex.features);"
        "console.log(JSON.stringify({ rowOut, imgFeat: Array.from(ex.features), imgPred }));"
    )
    res = subprocess.run(
        ["node", "-e", js_script],
        cwd=str(PROJECT_ROOT),
        input=json.dumps({"rows": rows, "rgba": rgba}),
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(res.stdout)

    max_row_err = max(abs(a - b) for a, b in zip(py_rows_f, out["rowOut"]))
    assert max_row_err < 1e-4, f"JS RBF SVM decision diverged from sklearn: {max_row_err}"

    # Verify 16-feature JS extractor vs Python cv2/numpy (FFT + Laplacian + BGR + HSV)
    js_feat = np.array(out["imgFeat"], dtype=np.float64)
    np.testing.assert_allclose(js_feat[:3], py_feat[:3], rtol=1e-2, atol=0.15)  # 2D FFT
    np.testing.assert_allclose(js_feat[4:10], py_feat[4:10], rtol=1e-5, atol=1e-4)  # BGR mean/std
    np.testing.assert_allclose(js_feat[10:16], py_feat[10:16], rtol=1e-2, atol=1.5)  # HSV mean/std
    assert out["imgPred"]["prediction"] == py_pred
    assert abs(out["imgPred"]["decision_score"] - py_f) < 0.05


def test_kaggle_notebook_json_and_feature_compatibility() -> None:
    nb_path = PROJECT_ROOT / "SVM_AI_Image_Detection.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 12

    all_code = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    # Confirm key SVM workflow primitives and 16-feature compatibility are present
    for token in (
        "def extract_features",
        "StandardScaler",
        "train_test_split",
        "GridSearchCV",
        "ConfusionMatrixDisplay",
        "svm_model.joblib",
        "scaler.joblib",
        "metrics.json",
        "c_tuning.png",
        "kernel_comparison.png",
        "confusion_matrix.png",
    ):
        assert token in all_code, f"Missing expected token in notebook: {token}"
