/* Pure client-side 16-feature image extractor (2D FFT, Laplacian, BGR, HSV) + exact scikit-learn SVM engine */

((root) => {
  "use strict";

  const IMG_SIZE = 128;
  const FFT_CORNER = 32;
  const FFT_EPS = 1e-8;

  const FEATURE_NAMES = [
    "FFT_Mean", "FFT_Std", "FFT_HighFreq", "Laplacian_Var",
    "B_Mean", "G_Mean", "R_Mean", "B_Std", "G_Std", "R_Std",
    "H_Mean", "S_Mean", "V_Mean", "H_Std", "S_Std", "V_Std",
  ];

  // Inferno colormap control stops for 2D FFT heatmap rendering
  const INFERNO_STOPS = [
    [0.0, [0, 0, 4]],
    [0.14, [31, 12, 72]],
    [0.29, [85, 15, 109]],
    [0.43, [136, 34, 106]],
    [0.57, [186, 54, 85]],
    [0.71, [227, 89, 51]],
    [0.86, [249, 140, 10]],
    [1.0, [252, 255, 164]],
  ];

  function infernoRgb(t) {
    const clamped = Math.max(0, Math.min(1, t));
    for (let i = 0; i < INFERNO_STOPS.length - 1; i++) {
      const [t0, c0] = INFERNO_STOPS[i];
      const [t1, c1] = INFERNO_STOPS[i + 1];
      if (clamped >= t0 && clamped <= t1) {
        const f = (clamped - t0) / (t1 - t0);
        return [
          Math.round(c0[0] + (c1[0] - c0[0]) * f),
          Math.round(c0[1] + (c1[1] - c0[1]) * f),
          Math.round(c0[2] + (c1[2] - c0[2]) * f),
        ];
      }
    }
    return INFERNO_STOPS[INFERNO_STOPS.length - 1][1];
  }

  // Iterative Radix-2 Cooley-Tukey 1D FFT (in-place on Float64Array real/imag of length power-of-2)
  function fft1d(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1.0;
        let wIm = 0.0;
        const half = len >> 1;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nextRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextRe;
        }
      }
    }
  }

  function computeFft2dLogMagnitude(gray, size = IMG_SIZE) {
    const re = new Float64Array(size * size);
    const im = new Float64Array(size * size);
    for (let i = 0; i < gray.length; i++) re[i] = gray[i];

    const rowRe = new Float64Array(size);
    const rowIm = new Float64Array(size);
    for (let y = 0; y < size; y++) {
      const off = y * size;
      for (let x = 0; x < size; x++) {
        rowRe[x] = re[off + x];
        rowIm[x] = 0.0;
      }
      fft1d(rowRe, rowIm);
      for (let x = 0; x < size; x++) {
        re[off + x] = rowRe[x];
        im[off + x] = rowIm[x];
      }
    }

    const colRe = new Float64Array(size);
    const colIm = new Float64Array(size);
    for (let x = 0; x < size; x++) {
      for (let y = 0; y < size; y++) {
        colRe[y] = re[y * size + x];
        colIm[y] = im[y * size + x];
      }
      fft1d(colRe, colIm);
      for (let y = 0; y < size; y++) {
        re[y * size + x] = colRe[y];
        im[y * size + x] = colIm[y];
      }
    }

    // Center-shift (fftshift) and compute log(abs + 1e-8)
    const half = size >> 1;
    const magnitude = new Float64Array(size * size);
    for (let y = 0; y < size; y++) {
      const sy = (y + half) % size;
      for (let x = 0; x < size; x++) {
        const sx = (x + half) % size;
        const idx = y * size + x;
        const mag = Math.hypot(re[idx], im[idx]);
        magnitude[sy * size + sx] = Math.log(mag + FFT_EPS);
      }
    }
    return magnitude;
  }

  function computeLaplacianVariance(gray, size = IMG_SIZE) {
    const n = size * size;
    const lap = new Float64Array(n);
    const reflect101 = (idx) => {
      if (idx < 0) return -idx;
      if (idx >= size) return 2 * size - idx - 2;
      return idx;
    };
    let sum = 0.0;
    for (let y = 0; y < size; y++) {
      const ym = reflect101(y - 1);
      const yp = reflect101(y + 1);
      for (let x = 0; x < size; x++) {
        const xm = reflect101(x - 1);
        const xp = reflect101(x + 1);
        const val =
          gray[ym * size + x] +
          gray[yp * size + x] +
          gray[y * size + xm] +
          gray[y * size + xp] -
          4.0 * gray[y * size + x];
        lap[y * size + x] = val;
        sum += val;
      }
    }
    const mean = sum / n;
    let sqSum = 0.0;
    for (let i = 0; i < n; i++) {
      const d = lap[i] - mean;
      sqSum += d * d;
    }
    return sqSum / n;
  }

  // Exact OpenCV BGR2HSV uint8 conversion: H in [0..179], S in [0..255], V in [0..255]
  function rgbToOpenCvHsv(r, g, b) {
    const maxv = Math.max(r, g, b);
    const minv = Math.min(r, g, b);
    const diff = maxv - minv;
    const v = maxv;
    const s = maxv === 0 ? 0 : Math.round((255.0 * diff) / maxv);
    let h = 0;
    if (diff !== 0) {
      if (maxv === r) h = (60.0 * (g - b)) / diff;
      else if (maxv === g) h = 120.0 + (60.0 * (b - r)) / diff;
      else h = 240.0 + (60.0 * (r - g)) / diff;
      if (h < 0) h += 360.0;
    }
    return [Math.round(h / 2.0) % 180, s, v];
  }

  function computeRadialPowerProfile(magnitude, size = IMG_SIZE, numBins = 32) {
    const cy = size / 2.0;
    const cx = size / 2.0;
    const maxR = Math.hypot(cx, cy);
    const sums = new Float64Array(numBins);
    const counts = new Uint32Array(numBins);

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const r = Math.hypot(x - cx, y - cy);
        let bin = Math.floor((r / maxR) * numBins);
        if (bin >= numBins) bin = numBins - 1;
        sums[bin] += magnitude[y * size + x];
        counts[bin] += 1;
      }
    }

    const profile = new Float64Array(numBins);
    for (let i = 0; i < numBins; i++) {
      profile[i] = counts[i] > 0 ? sums[i] / counts[i] : 0.0;
    }
    return profile;
  }

  function extractFeaturesFromRgba(rgbaPixels, size = IMG_SIZE) {
    const n = size * size;
    const gray = new Float64Array(n);
    const bArr = new Float64Array(n);
    const gArr = new Float64Array(n);
    const rArr = new Float64Array(n);
    const hArr = new Float64Array(n);
    const sArr = new Float64Array(n);
    const vArr = new Float64Array(n);

    for (let i = 0; i < n; i++) {
      const off = i * 4;
      const r = rgbaPixels[off];
      const g = rgbaPixels[off + 1];
      const b = rgbaPixels[off + 2];
      // OpenCV cv2.COLOR_BGR2GRAY rounded integer luminance
      gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      bArr[i] = b;
      gArr[i] = g;
      rArr[i] = r;
      const [h, s, v] = rgbToOpenCvHsv(r, g, b);
      hArr[i] = h;
      sArr[i] = s;
      vArr[i] = v;
    }

    const magnitude = computeFft2dLogMagnitude(gray, size);
    const meanStd = (arr) => {
      let sum = 0.0;
      for (let i = 0; i < arr.length; i++) sum += arr[i];
      const mean = sum / arr.length;
      let sq = 0.0;
      for (let i = 0; i < arr.length; i++) {
        const d = arr[i] - mean;
        sq += d * d;
      }
      return [mean, Math.sqrt(sq / arr.length)];
    };

    const [fftMean, fftStd] = meanStd(magnitude);
    let cornerSum = 0.0;
    for (let y = 0; y < FFT_CORNER; y++) {
      const off = y * size;
      for (let x = 0; x < FFT_CORNER; x++) cornerSum += magnitude[off + x];
    }
    const fftHighFreq = cornerSum / (FFT_CORNER * FFT_CORNER);
    const lapVar = computeLaplacianVariance(gray, size);

    const [bMean, bStd] = meanStd(bArr);
    const [gMean, gStd] = meanStd(gArr);
    const [rMean, rStd] = meanStd(rArr);
    const [hMean, hStd] = meanStd(hArr);
    const [sMean, sStd] = meanStd(sArr);
    const [vMean, vStd] = meanStd(vArr);

    const features = new Float64Array([
      fftMean, fftStd, fftHighFreq, lapVar,
      bMean, gMean, rMean, bStd, gStd, rStd,
      hMean, sMean, vMean, hStd, sStd, vStd,
    ]);

    const featureMap = {};
    for (let i = 0; i < FEATURE_NAMES.length; i++) {
      featureMap[FEATURE_NAMES[i]] = Number(features[i].toFixed(4));
    }

    const radialProfile = computeRadialPowerProfile(magnitude, size, 32);
    return { features, featureMap, magnitude, radialProfile };
  }

  function predictWithSvm(weights, rawFeatures) {
    const dim = weights.scaler_mean.length;
    const z = new Float64Array(dim);
    for (let j = 0; j < dim; j++) {
      z[j] = (rawFeatures[j] - weights.scaler_mean[j]) / weights.scaler_scale[j];
    }

    const svList = weights.support_vectors;
    const dual = weights.dual_coef;
    const kernel = String(weights.kernel || "rbf").toLowerCase();
    const gamma = Number(weights.gamma);
    const coef0 = Number(weights.coef0 || 0);
    const degree = Number(weights.degree || 3);

    let decision = Number(weights.intercept);
    for (let i = 0; i < svList.length; i++) {
      const sv = svList[i];
      let kVal = 0.0;
      if (kernel === "rbf") {
        let sqDist = 0.0;
        for (let j = 0; j < dim; j++) {
          const d = sv[j] - z[j];
          sqDist += d * d;
        }
        kVal = Math.exp(-gamma * sqDist);
      } else {
        let dot = 0.0;
        for (let j = 0; j < dim; j++) dot += sv[j] * z[j];
        if (kernel === "linear") kVal = dot;
        else if (kernel === "poly") kVal = Math.pow(gamma * dot + coef0, degree);
        else if (kernel === "sigmoid") kVal = Math.tanh(gamma * dot + coef0);
      }
      decision += dual[i] * kVal;
    }

    const classes = weights.classes || ["AI-Generated", "Real"];
    const negativeClass = String(classes[0]);
    const positiveClass = String(classes[1]);
    const prediction = decision >= 0 ? positiveClass : negativeClass;

    // Exact LIBSVM binary Platt scaling
    const fApB = -decision * Number(weights.probA) + Number(weights.probB);
    let pNeg;
    if (fApB >= 0) {
      const e = Math.exp(-fApB);
      pNeg = e / (1.0 + e);
    } else {
      pNeg = 1.0 / (1.0 + Math.exp(fApB));
    }
    const pPos = 1.0 - pNeg;

    const probabilities = {
      [negativeClass]: Number((pNeg * 100.0).toFixed(2)),
      [positiveClass]: Number((pPos * 100.0).toFixed(2)),
    };
    const confidence = probabilities[prediction];
    const marginZone = Math.abs(decision) < 1.0 ? "inside_margin" : "outside_margin";

    return {
      prediction,
      confidence,
      decision_score: Number(decision.toFixed(6)),
      positive_class: positiveClass,
      negative_class: negativeClass,
      margin_zone: marginZone,
      distance_abs: Number(Math.abs(decision).toFixed(4)),
      probabilities,
    };
  }

  function renderFftChartDataUrl(magnitude, radialProfile, size = IMG_SIZE) {
    const W = 760;
    const H = 360;
    const canvas = document.createElement("canvas");
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");

    // Optical darkroom obsidian background
    ctx.fillStyle = "#111214";
    ctx.fillRect(0, 0, W, H);

    // Compute min/max of magnitude
    let minM = Infinity;
    let maxM = -Infinity;
    for (let i = 0; i < magnitude.length; i++) {
      if (magnitude[i] < minM) minM = magnitude[i];
      if (magnitude[i] > maxM) maxM = magnitude[i];
    }
    const rangeM = maxM - minM || 1.0;

    // Left panel: 2D FFT Heatmap
    const specCanvas = document.createElement("canvas");
    specCanvas.width = size;
    specCanvas.height = size;
    const specCtx = specCanvas.getContext("2d");
    const imgData = specCtx.createImageData(size, size);
    for (let i = 0; i < magnitude.length; i++) {
      const norm = (magnitude[i] - minM) / rangeM;
      const [r, g, b] = infernoRgb(norm);
      const off = i * 4;
      imgData.data[off] = r;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = b;
      imgData.data[off + 3] = 255;
    }
    specCtx.putImageData(imgData, 0, 0);

    const specX = 28;
    const specY = 46;
    const specS = 276;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(specCanvas, specX, specY, specS, specS);
    ctx.strokeStyle = "rgba(237,237,237,0.14)";
    ctx.lineWidth = 1;
    ctx.strokeRect(specX, specY, specS, specS);

    // Colorbar
    const cbX = specX + specS + 12;
    const cbW = 14;
    for (let y = 0; y < specS; y++) {
      const [r, g, b] = infernoRgb(1.0 - y / specS);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(cbX, specY + y, cbW, 1);
    }
    ctx.strokeRect(cbX, specY, cbW, specS);
    ctx.fillStyle = "#a1a1a6";
    ctx.font = "11px monospace";
    ctx.textAlign = "left";
    ctx.fillText(maxM.toFixed(1), cbX + cbW + 6, specY + 10);
    ctx.fillText(((maxM + minM) / 2).toFixed(1), cbX + cbW + 6, specY + specS / 2 + 4);
    ctx.fillText(minM.toFixed(1), cbX + cbW + 6, specY + specS);

    // Left title
    ctx.fillStyle = "#ededed";
    ctx.font = "500 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("2D FFT Log-Magnitude", specX + specS / 2, 28);

    // Right panel: Radial Power Spectrum
    const rpX = 415;
    const rpY = 46;
    const rpW = 315;
    const rpH = 250;
    ctx.fillStyle = "#1b1d20";
    ctx.fillRect(rpX, rpY, rpW, rpH);
    ctx.strokeStyle = "rgba(240,239,233,0.12)";
    ctx.strokeRect(rpX, rpY, rpW, rpH);

    let rMin = Infinity;
    let rMax = -Infinity;
    for (let i = 0; i < radialProfile.length; i++) {
      if (radialProfile[i] < rMin) rMin = radialProfile[i];
      if (radialProfile[i] > rMax) rMax = radialProfile[i];
    }
    const rPad = (rMax - rMin) * 0.1 || 0.5;
    const yLo = rMin - rPad;
    const yHi = rMax + rPad;

    // Grid lines
    ctx.strokeStyle = "rgba(237,237,237,0.09)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    for (let k = 1; k <= 4; k++) {
      const gy = rpY + (rpH * k) / 5;
      ctx.beginPath();
      ctx.moveTo(rpX, gy);
      ctx.lineTo(rpX + rpW, gy);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Filled curve (single spectral teal accent)
    const pts = [];
    for (let i = 0; i < radialProfile.length; i++) {
      const px = rpX + (i / (radialProfile.length - 1)) * rpW;
      const py = rpY + rpH - ((radialProfile[i] - yLo) / (yHi - yLo)) * rpH;
      pts.push([px, py]);
    }
    ctx.beginPath();
    ctx.moveTo(pts[0][0], rpY + rpH);
    pts.forEach(([px, py]) => ctx.lineTo(px, py));
    ctx.lineTo(pts[pts.length - 1][0], rpY + rpH);
    ctx.closePath();
    ctx.fillStyle = "rgba(229,169,60,0.16)";
    ctx.fill();

    ctx.beginPath();
    pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.strokeStyle = "#e5a93c";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Right labels
    ctx.fillStyle = "#ededed";
    ctx.font = "500 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Radial Power Spectrum", rpX + rpW / 2, 28);

    ctx.fillStyle = "#a1a1a6";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText("Frekuensi Spasial (0=Low, 1=High)", rpX + rpW / 2, rpY + rpH + 34);
    ctx.font = "10px monospace";
    ctx.textAlign = "left";
    ctx.fillText("0.0", rpX, rpY + rpH + 16);
    ctx.textAlign = "center";
    ctx.fillText("0.5", rpX + rpW / 2, rpY + rpH + 16);
    ctx.textAlign = "right";
    ctx.fillText("1.0", rpX + rpW, rpY + rpH + 16);

    ctx.textAlign = "right";
    ctx.fillText(yHi.toFixed(1), rpX - 6, rpY + 10);
    ctx.fillText(yLo.toFixed(1), rpX - 6, rpY + rpH);

    return canvas.toDataURL("image/png");
  }

  function extractFromImageElement(imgEl) {
    const canvas = document.createElement("canvas");
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0, IMG_SIZE, IMG_SIZE);
    const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
    return extractFeaturesFromRgba(data, IMG_SIZE);
  }

  function createThumbnailDataUrl(imgEl, maxSide = 220) {
    const ratio = Math.min(1, maxSide / Math.max(imgEl.naturalWidth || maxSide, imgEl.naturalHeight || maxSide));
    const w = Math.max(1, Math.round((imgEl.naturalWidth || maxSide) * ratio));
    const h = Math.max(1, Math.round((imgEl.naturalHeight || maxSide) * ratio));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(imgEl, 0, 0, w, h);
    return c.toDataURL("image/jpeg", 0.78);
  }

  const exported = {
    FEATURE_NAMES,
    extractFeaturesFromRgba,
    extractFromImageElement,
    predictWithSvm,
    renderFftChartDataUrl,
    createThumbnailDataUrl,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    root.SvmWebEngine = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);
