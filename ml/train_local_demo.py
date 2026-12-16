"""Fast local SVM demo training script using mini_dataset/ai and mini_dataset/real.

Designed for live classroom presentation in front of lecturers.
If `mini_dataset/ai` and `mini_dataset/real` are empty, pass `--seed-demo` to
generate synthetic frequency/texture sample images for quick offline testing.

Usage:
    python ml/train_local_demo.py
    python ml/train_local_demo.py --seed-demo --samples-per-class 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.feature_extractor import ALLOWED_IMAGE_EXTENSIONS
from ml.svm_pipeline import TrainingConfig, run_svm_training_pipeline


def _has_images(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS for p in folder.iterdir())


def seed_demo_dataset(ai_dir: Path, real_dir: Path, count_per_class: int = 40, seed: int = 42) -> None:
    """Create realistic non-linearly-separable demo images so the local SVM pipeline can run offline.

    Produces two distinct visual regimes with realistic variance and mild overlap
    (e.g. sharp AI portraits vs soft-focus Real photos), allowing the lecturer to
    observe real differences across Linear, Poly, RBF, and Sigmoid kernels and C tuning.
    """
    ai_dir.mkdir(parents=True, exist_ok=True)
    real_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    y_grid, x_grid = np.mgrid[0:192, 0:192].astype(np.float32)

    for idx in range(count_per_class):
        # AI-like class: mixture of two modes (smooth saturated OR overly crisp periodic synthetic)
        ai_mode = idx % 2
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        if ai_mode == 0:
            # Smooth glossy diffusion-like gradient + faint periodic frequency peak
            base_r = 128 + 65 * np.sin(x_grid / rng.uniform(22, 42) + phase)
            base_g = 115 + 60 * np.cos(y_grid / rng.uniform(22, 42) + phase)
            base_b = 145 + 55 * np.sin((x_grid + y_grid) / rng.uniform(28, 52))
            harmonic = rng.uniform(4.0, 10.0) * np.sin(x_grid * 0.45 * np.pi) * np.cos(y_grid * 0.45 * np.pi)
            ai_img = np.stack([base_b + harmonic, base_g + harmonic, base_r + harmonic], axis=-1)
            ai_img = cv2.GaussianBlur(ai_img.astype(np.float32), (5, 5), sigmaX=float(rng.uniform(0.8, 1.8)))
            noise_sigma = float(rng.uniform(2.5, 9.0))
            ai_img = np.clip(ai_img + rng.normal(0, noise_sigma, ai_img.shape), 0, 255).astype(np.uint8)
        else:
            # High-contrast stylized synthetic render with sharp geometric glow + periodic grid
            bg = rng.integers(35, 160, size=(1, 1, 3), dtype=np.int32)
            canvas = np.full((192, 192, 3), bg, dtype=np.uint8)
            for _ in range(int(rng.integers(6, 12))):
                center = (int(rng.integers(24, 168)), int(rng.integers(24, 168)))
                radius = int(rng.integers(12, 42))
                color = tuple(int(c) for c in rng.integers(80, 250, size=3))
                cv2.circle(canvas, center, radius, color, -1, lineType=cv2.LINE_AA)
            grid_art = rng.uniform(5.0, 12.0) * np.sin(x_grid * 0.5 * np.pi) * np.sin(y_grid * 0.5 * np.pi)
            ai_float = canvas.astype(np.float32) + grid_art[..., None] + rng.normal(0, float(rng.uniform(5.0, 13.0)), canvas.shape)
            ai_img = np.clip(ai_float, 0, 255).astype(np.uint8)
        cv2.imwrite(str(ai_dir / f"demo_ai_{idx + 1:03d}.png"), ai_img)

        # Real camera-like class: natural scenes ranging from textured outdoor to soft indoor bokeh
        real_mode = idx % 2
        bg_color = rng.integers(60, 195, size=(1, 1, 3), dtype=np.int32)
        real_base = np.full((192, 192, 3), bg_color, dtype=np.float32)
        # Natural illumination gradient
        illum = rng.uniform(-30, 30) * (x_grid / 192.0) + rng.uniform(-25, 25) * (y_grid / 192.0)
        canvas = np.clip(real_base + illum[..., None] + rng.normal(0, float(rng.uniform(7.0, 16.0)), real_base.shape), 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(7, 16))):
            pt1 = (int(rng.integers(0, 192)), int(rng.integers(0, 192)))
            pt2 = (int(rng.integers(0, 192)), int(rng.integers(0, 192)))
            color = tuple(int(c) for c in rng.integers(25, 230, size=3))
            thickness = int(rng.integers(1, 3))
            if rng.random() > 0.45:
                cv2.line(canvas, pt1, pt2, color, thickness, lineType=cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, pt1, pt2, color, thickness)
        if real_mode == 1:
            # Slight shallow-DOF camera blur (creates realistic overlap with smooth AI samples)
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=float(rng.uniform(0.5, 1.3)))
        noisy = np.clip(canvas.astype(np.float32) + rng.normal(0, float(rng.uniform(6.0, 13.0)), canvas.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(real_dir / f"demo_real_{idx + 1:03d}.png"), noisy)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo training SVM cepat pada mini_dataset lokal.")
    parser.add_argument("--mini-dir", type=Path, default=PROJECT_ROOT / "mini_dataset")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument(
        "--seed-demo",
        action="store_true",
        help="Buat sampel sintetis demo otomatis jika mini_dataset/ai & real masih kosong.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=40,
        help="Jumlah gambar demo per kelas saat menggunakan --seed-demo (default: 40).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ai_dir = args.mini_dir / "ai"
    real_dir = args.mini_dir / "real"

    if not (_has_images(ai_dir) and _has_images(real_dir)):
        if args.seed_demo:
            print(f"Membuat mini_dataset demo ({args.samples_per_class} gambar/kelas) di '{args.mini_dir}'...")
            seed_demo_dataset(ai_dir, real_dir, count_per_class=args.samples_per_class)
        else:
            ai_dir.mkdir(parents=True, exist_ok=True)
            real_dir.mkdir(parents=True, exist_ok=True)
            raise SystemExit(
                f"Folder '{ai_dir}' dan '{real_dir}' belum berisi gambar.\n"
                "Letakkan gambar contoh ke kedua folder tersebut, atau jalankan:\n"
                "    python ml/train_local_demo.py --seed-demo"
            )

    config = TrainingConfig(
        ai_dir=ai_dir,
        real_dir=real_dir,
        models_dir=PROJECT_ROOT / "models",
        eval_dir=PROJECT_ROOT / "static" / "eval",
        max_samples_per_class=args.max_samples,
        random_state=42,
        cv_folds=5,
        training_mode="local_demo",
    )
    run_svm_training_pipeline(config, verbose=True)


if __name__ == "__main__":
    main()
