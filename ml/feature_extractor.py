"""Shared image feature extraction and 2D FFT spectrum visualization module.

CRITICAL COMPATIBILITY CONTRACT:
The 16-feature vector returned by `extract_features(image_path)` MUST stay
identical in order, preprocessing, and mathematical definition to Cell 2 of
the Kaggle training notebook (`SVM_AI_Image_Detection.ipynb`) so models
trained on Kaggle drop straight into `models/` without feature mismatch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

IMAGE_SIZE: Tuple[int, int] = (128, 128)
FFT_CORNER_SIZE: int = 32
FFT_EPSILON: float = 1e-8

FEATURE_NAMES: Tuple[str, ...] = (
    "FFT_Mean",
    "FFT_Std",
    "FFT_HighFreq",
    "Laplacian_Var",
    "B_Mean",
    "G_Mean",
    "R_Mean",
    "B_Std",
    "G_Std",
    "R_Std",
    "H_Mean",
    "S_Mean",
    "V_Mean",
    "H_Std",
    "S_Std",
    "V_Std",
)

ALLOWED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def load_image_bgr(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Load an image in BGR format with full Unicode path support on Windows."""
    path = Path(image_path)
    if not path.is_file():
        return None

    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        return img
    except (OSError, cv2.error):
        return None


def _compute_fft_log_magnitude(gray_image: np.ndarray) -> np.ndarray:
    """Compute centered 2D FFT log-magnitude spectrum for a grayscale image."""
    fft_2d = np.fft.fft2(gray_image)
    fft_shifted = np.fft.fftshift(fft_2d)
    return np.log(np.abs(fft_shifted) + FFT_EPSILON)


def extract_features_from_array(img_bgr: np.ndarray) -> np.ndarray:
    """Extract the canonical 16-dimensional feature vector from a BGR ndarray."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Input image must be a valid 3-channel BGR numpy array.")

    resized = cv2.resize(img_bgr, IMAGE_SIZE)

    # 1. Frequency domain features (2D FFT log-magnitude spectrum)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    magnitude = _compute_fft_log_magnitude(gray)
    fft_mean = float(np.mean(magnitude))
    fft_std = float(np.std(magnitude))
    fft_high_freq = float(np.mean(magnitude[:FFT_CORNER_SIZE, :FFT_CORNER_SIZE]))

    # 2. Texture / sharpness feature (Laplacian variance)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 3. Color statistics (Mean & Std across BGR and HSV channels)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    bgr_means = np.mean(resized, axis=(0, 1))
    bgr_stds = np.std(resized, axis=(0, 1))
    hsv_means = np.mean(hsv, axis=(0, 1))
    hsv_stds = np.std(hsv, axis=(0, 1))

    features = np.hstack(
        [
            [fft_mean, fft_std, fft_high_freq, laplacian_var],
            bgr_means,
            bgr_stds,
            hsv_means,
            hsv_stds,
        ]
    ).astype(np.float64)
    return features


def extract_features(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Extract the canonical 16-dimensional numeric feature vector from an image file."""
    img = load_image_bgr(image_path)
    if img is None:
        return None
    return extract_features_from_array(img)


def extract_feature_dict(image_path: Union[str, Path]) -> Optional[Dict[str, float]]:
    """Return extracted features mapped to their human-readable column names."""
    features = extract_features(image_path)
    if features is None:
        return None
    return {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, features)}


def compute_radial_power_profile(
    magnitude: np.ndarray,
    num_bins: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute azimuthally averaged radial power spectrum from center to periphery."""
    height, width = magnitude.shape
    cy, cx = height / 2.0, width / 2.0
    y_idx, x_idx = np.indices((height, width))
    radii = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2)
    max_radius = float(np.max(radii))

    bin_edges = np.linspace(0.0, max_radius, num_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    profile = np.zeros(num_bins, dtype=np.float64)

    for idx in range(num_bins):
        mask = (radii >= bin_edges[idx]) & (
            radii <= bin_edges[idx + 1] if idx == num_bins - 1 else radii < bin_edges[idx + 1]
        )
        profile[idx] = float(np.mean(magnitude[mask])) if np.any(mask) else 0.0

    normalized_freq = bin_centers / max_radius if max_radius > 0 else bin_centers
    return normalized_freq, profile


def save_fft_spectrum_from_array(
    img_bgr: np.ndarray,
    output_path: Union[str, Path],
) -> Path:
    """Generate and save a 2D FFT spectrum & radial power PNG from a decoded BGR ndarray."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Input image must be a valid 3-channel BGR numpy array.")

    resized = cv2.resize(img_bgr, IMAGE_SIZE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    magnitude = _compute_fft_log_magnitude(gray)
    norm_freq, radial_profile = compute_radial_power_profile(magnitude)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(7.6, 3.6), dpi=130)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#0f172a")

    # Left panel: 2D centered log-magnitude FFT spectrum
    ax_spec = axes[0]
    ax_spec.set_facecolor("#0f172a")
    im = ax_spec.imshow(magnitude, cmap="inferno", aspect="equal")
    ax_spec.set_title("2D FFT Log-Magnitude", color="#f8fafc", fontsize=10, fontweight="bold", pad=8)
    ax_spec.set_xticks([])
    ax_spec.set_yticks([])
    for spine in ax_spec.spines.values():
        spine.set_edgecolor("#334155")
    cbar = fig.colorbar(im, ax=ax_spec, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7)
    cbar.outline.set_edgecolor("#334155")

    # Right panel: Radial power spectrum profile
    ax_rad = axes[1]
    ax_rad.set_facecolor("#1e293b")
    ax_rad.plot(norm_freq, radial_profile, color="#38bdf8", linewidth=2.0)
    ax_rad.fill_between(norm_freq, radial_profile, np.min(radial_profile), color="#38bdf8", alpha=0.16)
    ax_rad.set_title("Radial Power Spectrum", color="#f8fafc", fontsize=10, fontweight="bold", pad=8)
    ax_rad.set_xlabel("Frekuensi Spasial (0=Low, 1=High)", color="#cbd5e1", fontsize=8)
    ax_rad.set_ylabel("Log Magnitude", color="#cbd5e1", fontsize=8)
    ax_rad.tick_params(colors="#cbd5e1", labelsize=7.5)
    ax_rad.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    for spine in ax_rad.spines.values():
        spine.set_edgecolor("#334155")

    fig.tight_layout(pad=1.2)
    fig.savefig(str(out_file), facecolor=fig.get_facecolor(), bbox_inches="tight")
    fig.clear()

    return out_file


def save_fft_spectrum(
    image_path: Union[str, Path],
    output_path: Union[str, Path],
) -> Path:
    """Generate and save a 2D FFT spectrum & radial power visualization PNG from file path."""
    img = load_image_bgr(image_path)
    if img is None:
        raise ValueError(f"Unable to read image for FFT visualization: {image_path}")
    return save_fft_spectrum_from_array(img, output_path)
