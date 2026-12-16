"""Full SVM training script for Kaggle 'AI Detection Dataset' (malaxmels, ~15 GB).

Usage:
    python -m ml.train_kaggle --data-dir /kaggle/input/ai-detection-dataset
    python -m ml.train_kaggle --ai-dir path/to/ai --real-dir path/to/real --max-samples 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.svm_pipeline import (
    TrainingConfig,
    run_svm_training_from_dataframe,
    run_svm_training_pipeline,
)
import pandas as pd

AI_DIR_CANDIDATES = ("ai", "AI", "ai_generated", "AI_Generated", "fake", "Fake", "synthetic")
REAL_DIR_CANDIDATES = ("real", "Real", "human", "Human", "authentic", "Authentic")


def resolve_dataset_dirs(
    data_dir: Optional[Path],
    ai_dir: Optional[Path],
    real_dir: Optional[Path],
) -> Tuple[Path, Path]:
    """Resolve AI and Real class directories either from explicit args or auto-discovery."""
    if ai_dir and real_dir:
        return ai_dir, real_dir

    if data_dir is None:
        raise ValueError("Berikan --data-dir atau pasangan --ai-dir dan --real-dir.")

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {data_dir}")

    found_ai: Optional[Path] = None
    found_real: Optional[Path] = None

    for candidate in AI_DIR_CANDIDATES:
        matches = [p for p in data_dir.rglob(candidate) if p.is_dir()]
        if matches:
            found_ai = matches[0]
            break

    for candidate in REAL_DIR_CANDIDATES:
        matches = [p for p in data_dir.rglob(candidate) if p.is_dir()]
        if matches:
            found_real = matches[0]
            break

    if not found_ai or not found_real:
        raise FileNotFoundError(
            f"Tidak dapat menemukan subfolder kelas AI dan Real di dalam '{data_dir}'. "
            "Gunakan argumen eksplisit --ai-dir dan --real-dir."
        )
    return found_ai, found_real


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training SVM lengkap untuk dataset Kaggle AI Detection Dataset (malaxmels)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/kaggle/input/ai-detection-dataset"),
        help="Folder root dataset Kaggle (akan mencari subfolder ai & real secara otomatis).",
    )
    parser.add_argument("--ai-dir", type=Path, default=None, help="Path eksplisit folder gambar AI.")
    parser.add_argument("--real-dir", type=Path, default=None, help="Path eksplisit folder gambar Real.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Jumlah sampel maksimum per kelas (default: 2000 -> total 4.000 gambar seimbang).",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=None,
        help="Path kaggle_features.csv hasil ekstraksi Kaggle untuk refit native lokal (bebas mismatch versi sklearn).",
    )
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--eval-dir", type=Path, default=PROJECT_ROOT / "static" / "eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.features_csv is not None:
        if not args.features_csv.is_file():
            raise FileNotFoundError(f"File fitur CSV tidak ditemukan: {args.features_csv}")
        print(f"Memuat fitur Kaggle dari '{args.features_csv}' dan melatih ulang model native lokal...")
        df_features = pd.read_csv(args.features_csv)
        run_svm_training_from_dataframe(
            df_features,
            models_dir=args.models_dir,
            eval_dir=args.eval_dir,
            random_state=42,
            cv_folds=5,
            n_jobs=1,
            training_mode="kaggle",
            verbose=True,
        )
        return

    ai_dir, real_dir = resolve_dataset_dirs(args.data_dir, args.ai_dir, args.real_dir)
    config = TrainingConfig(
        ai_dir=ai_dir,
        real_dir=real_dir,
        models_dir=args.models_dir,
        eval_dir=args.eval_dir,
        max_samples_per_class=args.max_samples,
        random_state=42,
        cv_folds=5,
        training_mode="kaggle",
    )
    run_svm_training_pipeline(config, verbose=True)


if __name__ == "__main__":
    main()
