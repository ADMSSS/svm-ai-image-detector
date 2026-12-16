"""FastAPI desktop web application for SVM-based AI vs. Real image detection."""

from __future__ import annotations

from io import BytesIO
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

import database
from ml.feature_extractor import (
    ALLOWED_IMAGE_EXTENSIONS,
    FEATURE_NAMES,
    extract_features_from_array,
    load_image_bgr,
    save_fft_spectrum_from_array,
)
from ml.model_store import FeatureMismatchError, ModelNotReadyError, ModelStore

Image.MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_PIL_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP"})

logger = logging.getLogger("svm_ai_detector")

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def _sanitize_display_name(raw_name: Optional[str]) -> str:
    base = Path(raw_name or "uploaded_image.png").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip()
    if not cleaned:
        return "uploaded_image.png"
    parsed = Path(cleaned)
    suffix = parsed.suffix[:16]
    stem = parsed.stem[:104] or "uploaded_image"
    return f"{stem}{suffix}"


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file in chunks and reject early if payload exceeds max_bytes."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MiB
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Ukuran gambar melebihi batas maksimum 15 MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_image_payload(content: bytes) -> None:
    """Verify magic bytes, allowed format, and safe pixel dimensions in memory before disk write."""
    try:
        with Image.open(BytesIO(content)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Header file gambar tidak valid atau format tidak didukung (gunakan JPG, PNG, WEBP, atau BMP).",
                )
            img.verify()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail="Resolusi gambar terlalu besar (melebihi batas aman 25 megapiksel).",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak dapat didekode. Pastikan file gambar asli dan tidak rusak.",
        ) from exc


def _safe_remove_static_file(
    url_path: str,
    allowed_dir: Path,
    static_root: Path,
    required_prefix: Optional[str] = None,
) -> None:
    """Safely delete a generated upload or FFT preview file inside an allowed static subdirectory."""
    if not url_path or not url_path.startswith("/static/"):
        return
    rel_part = url_path.removeprefix("/static/").split("?", 1)[0]
    candidate = (static_root / rel_part).resolve()
    allowed_resolved = allowed_dir.resolve()
    try:
        candidate.relative_to(allowed_resolved)
    except ValueError:
        return
    if required_prefix and not candidate.name.startswith(required_prefix):
        return
    if candidate.is_file():
        try:
            candidate.unlink()
        except OSError:
            logger.warning("Could not remove file: %s", candidate)


def create_app(
    *,
    db_path: Path = database.DEFAULT_DB_PATH,
    models_dir: Path = PROJECT_ROOT / "models",
    static_dir: Path = PROJECT_ROOT / "static",
    templates_dir: Path = PROJECT_ROOT / "templates",
) -> FastAPI:
    """Application factory enabling isolated testing and clean startup lifecycle."""
    uploads_dir = static_dir / "uploads"
    eval_dir = static_dir / "eval"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    store = ModelStore(models_dir=models_dir, eval_dir=eval_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        database.init_db(db_path)
        yield

    application = FastAPI(
        title="SVM AI Image Detector",
        description="Deteksi Gambar AI-Generated vs. Real berbasis Support Vector Machine (SVM).",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    templates = Jinja2Templates(directory=str(templates_dir))

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in SVM AI Detector API: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Terjadi kesalahan internal pada server. Periksa log aplikasi untuk detail.",
            },
        )

    @application.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html", {"request": request})

    @application.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "success": True,
            "status": "ok",
            **store.status(),
        }

    @application.post("/api/predict")
    async def predict_image(file: UploadFile = File(...)) -> Dict[str, Any]:
        start_time = time.perf_counter()

        # Check model readiness early before doing heavy work
        artifact_status = store.status()
        if not (artifact_status["model_ready"] and artifact_status["scaler_ready"]):
            raise HTTPException(
                status_code=503,
                detail=(
                    "Model SVM (.joblib) belum tersedia di folder models/. "
                    "Jalankan 'python ml/train_local_demo.py --seed-demo' untuk demo lokal cepat, "
                    "atau salin svm_model.joblib dan scaler.joblib hasil training Kaggle ke folder models/."
                ),
            )

        display_name = _sanitize_display_name(file.filename)
        ext = Path(display_name).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Format file '{ext or 'tidak diketahui'}' tidak didukung. "
                    "Gunakan gambar berformat JPG, JPEG, PNG, WEBP, atau BMP."
                ),
            )

        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="File yang diunggah bukan file gambar yang valid.",
            )

        content = await _read_upload_bounded(file, MAX_UPLOAD_BYTES)
        if not content:
            raise HTTPException(status_code=400, detail="File gambar kosong (0 byte).")

        await run_in_threadpool(_validate_image_payload, content)

        scan_token = uuid.uuid4().hex[:12]
        saved_upload = uploads_dir / f"scan_{scan_token}{ext}"
        saved_fft = eval_dir / f"fft_preview_{scan_token}.png"
        saved_upload.write_bytes(content)

        def _run_inference_sync():
            img_bgr = load_image_bgr(saved_upload)
            if img_bgr is None:
                return None, None
            feats = extract_features_from_array(img_bgr)
            prediction_result = store.predict(feats)
            save_fft_spectrum_from_array(img_bgr, saved_fft)
            return feats, prediction_result

        try:
            features, pred = await run_in_threadpool(_run_inference_sync)
            if features is None or pred is None:
                raise HTTPException(
                    status_code=400,
                    detail="Gambar tidak dapat didekode. Pastikan file gambar tidak rusak.",
                )
        except HTTPException:
            saved_upload.unlink(missing_ok=True)
            saved_fft.unlink(missing_ok=True)
            raise
        except ModelNotReadyError as exc:
            saved_upload.unlink(missing_ok=True)
            saved_fft.unlink(missing_ok=True)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except FeatureMismatchError as exc:
            saved_upload.unlink(missing_ok=True)
            saved_fft.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            saved_upload.unlink(missing_ok=True)
            saved_fft.unlink(missing_ok=True)
            logger.exception("Prediction failed: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Gagal memproses gambar pada pipeline SVM. Periksa format gambar dan integritas model.",
            ) from exc

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        filepath_url = f"/static/uploads/{saved_upload.name}"
        fft_url = f"/static/eval/{saved_fft.name}"

        try:
            record = database.create_scan_record(
                filename=display_name,
                filepath=filepath_url,
                fft_image_path=fft_url,
                prediction=pred.prediction,
                confidence=pred.confidence,
                decision_score=pred.decision_score,
                processing_time_ms=elapsed_ms,
                db_path=db_path,
            )
        except Exception as exc:
            saved_upload.unlink(missing_ok=True)
            saved_fft.unlink(missing_ok=True)
            logger.exception("Failed persisting scan record to SQLite: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="Gagal menyimpan hasil deteksi ke database SQLite.",
            ) from exc

        feature_map = {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, features)}

        return {
            "success": True,
            "record": record,
            "hyperplane": {
                "decision_score": pred.decision_score,
                "sign": "positive" if pred.decision_score >= 0 else "negative",
                "positive_class": pred.positive_class,
                "negative_class": pred.negative_class,
                "margin_zone": pred.margin_zone,
                "distance_abs": round(abs(pred.decision_score), 4),
            },
            "probabilities": pred.probabilities,
            "features": feature_map,
        }

    @application.get("/api/history")
    async def get_history(
        prediction: Optional[str] = Query(default=None, description="Filter: AI-Generated, Real, atau all"),
        search: Optional[str] = Query(default=None, description="Filter substring nama file"),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> Dict[str, Any]:
        items = database.list_scan_records(
            prediction=prediction,
            search=search,
            limit=limit,
            db_path=db_path,
        )
        summary = database.get_history_summary(db_path=db_path)
        return {
            "success": True,
            "items": items,
            "summary": summary,
        }

    @application.delete("/api/history/{scan_id}")
    async def delete_history(scan_id: int) -> Dict[str, Any]:
        if scan_id <= 0:
            raise HTTPException(status_code=400, detail="ID riwayat tidak valid.")

        deleted = database.delete_scan_record(scan_id, db_path=db_path)
        if deleted is None:
            raise HTTPException(
                status_code=404,
                detail=f"Riwayat deteksi dengan ID {scan_id} tidak ditemukan.",
            )

        _safe_remove_static_file(deleted["filepath"], uploads_dir, static_dir, required_prefix="scan_")
        _safe_remove_static_file(deleted["fft_image_path"], eval_dir, static_dir, required_prefix="fft_preview_")

        return {
            "success": True,
            "deleted_id": scan_id,
            "message": "Riwayat deteksi berhasil dihapus.",
        }

    @application.get("/api/metrics")
    async def get_metrics() -> Dict[str, Any]:
        try:
            return store.load_metrics_payload()
        except ValueError as exc:
            logger.warning("Invalid metrics.json payload: %s", exc)
            raise HTTPException(
                status_code=500,
                detail="File models/metrics.json rusak atau format JSON tidak valid. Latih ulang model untuk memperbarui.",
            ) from exc

    return application


app = create_app()
