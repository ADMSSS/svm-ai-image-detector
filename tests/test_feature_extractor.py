"""Unit tests for shared 16-feature image extractor and FFT spectrum generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.feature_extractor import (
    FEATURE_NAMES,
    extract_feature_dict,
    extract_features,
    save_fft_spectrum,
)


def _create_sample_image(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(160, 200, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def test_extract_features_returns_exact_16_dimensions(tmp_path: Path) -> None:
    img_path = _create_sample_image(tmp_path / "sample.png", seed=1)
    vec = extract_features(img_path)

    assert vec is not None
    assert vec.shape == (16,)
    assert len(FEATURE_NAMES) == 16
    assert np.all(np.isfinite(vec))


def test_extract_features_matches_notebook_cell_2_formula(tmp_path: Path) -> None:
    img_path = _create_sample_image(tmp_path / "formula_check.png", seed=7)
    actual = extract_features(img_path)

    # Exact reference formula from Notebook Cell 2
    img = cv2.resize(cv2.imread(str(img_path)), (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    magnitude = np.log(np.abs(np.fft.fftshift(np.fft.fft2(gray))) + 1e-8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    expected = np.hstack(
        [
            [
                np.mean(magnitude),
                np.std(magnitude),
                np.mean(magnitude[:32, :32]),
                cv2.Laplacian(gray, cv2.CV_64F).var(),
            ],
            np.mean(img, axis=(0, 1)),
            np.std(img, axis=(0, 1)),
            np.mean(hsv, axis=(0, 1)),
            np.std(hsv, axis=(0, 1)),
        ]
    )

    assert actual is not None
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


def test_extract_features_returns_none_for_missing_or_corrupt_file(tmp_path: Path) -> None:
    assert extract_features(tmp_path / "missing.png") is None

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not-a-valid-image")
    assert extract_features(corrupt) is None


def test_extract_feature_dict_contains_all_named_columns(tmp_path: Path) -> None:
    img_path = _create_sample_image(tmp_path / "named.jpg", seed=3)
    mapping = extract_feature_dict(img_path)
    assert mapping is not None
    assert list(mapping.keys()) == list(FEATURE_NAMES)


def test_save_fft_spectrum_creates_nonempty_png(tmp_path: Path) -> None:
    img_path = _create_sample_image(tmp_path / "fft_in.png", seed=9)
    out_path = tmp_path / "eval" / "fft_preview.png"
    result_path = save_fft_spectrum(img_path, out_path)

    assert result_path == out_path
    assert out_path.is_file()
    assert out_path.stat().st_size > 1000


def test_save_fft_spectrum_raises_for_invalid_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_fft_spectrum(tmp_path / "does_not_exist.png", tmp_path / "out.png")
