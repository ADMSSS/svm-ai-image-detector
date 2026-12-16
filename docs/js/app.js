/* SVM AI Image Detector - GitHub Pages Static Controller (Client-Side SVM + LocalStorage History) */

(() => {
  "use strict";

  const STORAGE_KEY = "svm_ai_detector_history_v1";
  const MAX_HISTORY_ITEMS = 30;
  const MAX_CLIENT_UPLOAD_BYTES = 15 * 1024 * 1024;

  const state = {
    activeTab: "scanner",
    selectedFile: null,
    selectedObjectUrl: null,
    weights: null,
    metrics: null,
    historyItems: [],
    activeWorkflowStep: 0,
  };

  const TAB_META = {
    scanner: {
      title: "Deteksi Gambar AI vs. Real",
      subtitle: "Inferensi 100% client-side: ekstraksi 2D FFT 16 fitur dan hyperplane SVM langsung di browser.",
    },
    history: {
      title: "Riwayat Deteksi (Browser LocalStorage)",
      subtitle: "Daftar gambar yang pernah dipindai di sesi browser ini lengkap dengan skor f(x).",
    },
    evaluation: {
      title: "Evaluasi & Eksperimen SVM",
      subtitle: "Hasil aktual training Kaggle 15 GB (4.000 sampel): 3 skenario split x 4 kernel, C tuning & Support Vectors.",
    },
    workflow: {
      title: "Alur Pemodelan SVM (7 Langkah)",
      subtitle: "Diagram interaktif tahapan Scikit-Learn SVM sesuai materi perkuliahan.",
    },
  };

  const WORKFLOW_STEPS = [
    {
      num: 1,
      short: "Baca Dataset",
      title: "1. Baca dan Pahami Dataset (15 GB Balanced Sampling)",
      slide: "Slide 20 & Notebook Sel 3-6",
      theory:
        "Dataset Kaggle AI Detection berukuran ~15 GB (56.558 gambar). Karena kernel SVM mahal pada dataset sangat besar (Slide 24), dilakukan balanced sampling 50:50 sebelum ekstraksi fitur ke Pandas DataFrame.",
      impl:
        "SVM_AI_Image_Detection.ipynb dan ml/feature_extractor.py mengekstrak 16 fitur numerik per gambar (resize 128x128): 3 fitur 2D FFT, 1 Laplacian Variance, 6 statistik warna BGR, dan 6 statistik warna HSV.",
      code:
        "df = pd.DataFrame(data_rows, columns=FEATURE_NAMES)\ndf['Label'] = labels\ndf.info()\nprint(df['Label'].value_counts())",
      liveFn: (m) => {
        if (!m || !m.dataset_summary) return "Memuat statistik dataset dari metrics.json...";
        const ds = m.dataset_summary;
        const dist = ds.class_distribution
          ? Object.entries(ds.class_distribution).map(([k, v]) => `${k}: ${v}`).join(" | ")
          : "-";
        return `Total sampel: ${ds.total_samples} gambar | Fitur: ${ds.num_features} kolom | Distribusi: ${dist}`;
      },
    },
    {
      num: 2,
      short: "Fitur & Target",
      title: "2. Tentukan Fitur Independen (X) dan Target Dependen (y)",
      slide: "Slide 2, 20 & Notebook Sel 7",
      theory:
        "SVM adalah algoritma supervised learning yang mempelajari pasangan fitur numerik X dan label kelas y untuk mencari hyperplane pemisah optimal dengan margin maksimum.",
      impl:
        "Variabel X berisi 16 fitur numerik (FFT_Mean..V_Std) dan y adalah label biner 'AI-Generated' vs 'Real'.",
      code: "X = df.iloc[:, :-1].values  # (4000, 16)\ny = df['Label'].values      # AI-Generated vs Real",
      liveFn: (m) => `Dimensi X: 16 fitur numerik | Kelas y: ${(m && m.classes ? m.classes : ["AI-Generated", "Real"]).join(" vs ")}`,
    },
    {
      num: 3,
      short: "Train-Test Split",
      title: "3. Train-Test Split 3 Skenario (Sebelum Scaling)",
      slide: "Slide 20, 25 & Notebook Sel 8a",
      theory:
        "Pemisahan data latih dan data uji WAJIB dilakukan sebelum Feature Scaling agar statistik data uji tidak bocor (anti data leakage), memakai stratify=y dan random_state=42.",
      impl:
        "Menguji 3 skenario praktikum: 80%:20% (3.200:800), 70%:30% (2.800:1.200), dan 60%:40% (2.400:1.600).",
      code: "X_train_80, X_test_20, y_train_80, y_test_20 = train_test_split(\n    X, y, test_size=0.2, stratify=y, random_state=42\n)",
      liveFn: (m) => {
        const ds = m && m.dataset_summary ? m.dataset_summary : {};
        return `Skenario utama (80:20) -> Train: ${ds.train_samples_primary || 3200} | Test: ${ds.test_samples_primary || 800}`;
      },
    },
    {
      num: 4,
      short: "Feature Scaling",
      title: "4. Feature Scaling dengan StandardScaler (Tanpa Data Leakage)",
      slide: "Slide 24, 25 & Notebook Sel 8b",
      theory:
        "SVM berbasis jarak dan dot-product sehingga sensitif terhadap skala fitur. StandardScaler menyamakan semua fitur ke mean=0 dan std=1.",
      impl:
        "fit_transform() hanya dijalankan pada X_train, lalu parameter mean dan scale diekspor ke svm_weights.json untuk menormalisasi gambar baru di browser.",
      code: "scaler = StandardScaler()\nX_train_sc = scaler.fit_transform(X_train)\nX_test_sc  = scaler.transform(X_test)  # Tanpa fit ulang!",
      liveFn: () => "Parameter mean & scale StandardScaler aktif di docs/data/svm_weights.json.",
    },
    {
      num: 5,
      short: "Latih SVC & Kernel",
      title: "5. Latih Model SVC, Eksperimen 4 Kernel & Tuning C/Gamma/Degree",
      slide: "Slide 10-19 & Notebook Sel 9-10",
      theory:
        "Soft Margin SVM menggunakan parameter C (penalti slack variable xi) untuk menyeimbangkan lebar margin (2 / ||w||) dan error latih, dibantu Kernel Trick (Linear, Poly, RBF, Sigmoid).",
      impl:
        "Membandingkan 4 kernel x 3 split (12 uji), lalu menjalankan 5-Fold GridSearchCV dalam Pipeline untuk C in [0.1, 1, 10], gamma, dan degree.",
      code: "grid = GridSearchCV(\n    Pipeline([('scaler', StandardScaler()), ('svc', SVC())]),\n    param_grid, cv=5, scoring='accuracy'\n)",
      liveFn: (m) => {
        if (!m || !m.best_params) return "-";
        const bp = m.best_params;
        return `Terbaik -> Kernel: ${String(bp.kernel).toUpperCase()}, C=${bp.C}, Gamma=${bp.gamma} | CV Acc: ${formatPct(m.cv_best_score)}`;
      },
    },
    {
      num: 6,
      short: "Prediksi Testing",
      title: "6. Prediksi Data Testing & Fungsi Keputusan Hyperplane",
      slide: "Slide 4-5, 20 & Notebook Sel 11-12",
      theory:
        "Sampel uji dievaluasi oleh fungsi keputusan kernel f(x) = sum(alpha_i y_i K(x_i, x)) + b. Tanda f(x) menentukan kelas (f < 0 AI-Generated, f > 0 Real).",
      impl:
        "Seluruh 2.125 Support Vectors dan koefisien dual diekspor ke JSON (338 KB) sehingga browser menjalankan fungsi keputusan yang persis sama dengan Scikit-Learn.",
      code: "f(x) = sum_{i in SV} (dual_coef_i * exp(-gamma * ||z - sv_i||^2)) + b",
      liveFn: (m) => {
        if (!m) return "-";
        const svDetail = Object.entries(m.support_vectors_by_class || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(", ");
        return `Total Support Vectors: ${m.total_support_vectors} (${svDetail})`;
      },
    },
    {
      num: 7,
      short: "Evaluasi & Deploy",
      title: "7. Evaluasi Komprehensif & Deploy ke GitHub Pages",
      slide: "Slide 21-22 & Notebook Sel 11-12",
      theory:
        "Evaluasi dilakukan pada 800 gambar unseen menggunakan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix (TP, TN, FP, FN).",
      impl:
        "Artefak Kaggle (metrics.json, 3 grafik PNG, dan bobot SVM JSON) di-deploy otomatis melalui GitHub Pages (folder docs/) serta tersedia Docker/FastAPI untuk deployment full-stack.",
      code: "python -m ml.export_web_model  # -> docs/data/svm_weights.json + eval/*.png",
      liveFn: (m) =>
        m
          ? `Test Acc: ${formatPct(m.accuracy)} | Precision: ${formatPct(m.precision)} | Recall: ${formatPct(m.recall)} | F1: ${formatPct(m.f1_score)}`
          : "-",
    },
  ];

  function $(id) {
    return document.getElementById(id);
  }

  function formatPct(value) {
    if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) return "-";
    const num = Number(value);
    const pct = num <= 1.0 ? num * 100.0 : num;
    return `${pct.toFixed(2)}%`;
  }

  function formatDec(value, digits = 4) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
    return Number(value).toFixed(digits);
  }

  function showGlobalAlert(message, tone = "warning") {
    const el = $("global-alert");
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    const styles = {
      warning: "border-amber-300 bg-amber-50 text-amber-950",
      error: "border-red-300 bg-red-50 text-red-900",
      info: "border-blue-200 bg-blue-50 text-blue-950",
    };
    el.className = `mx-4 mt-4 rounded-lg border px-4 py-3 text-sm font-medium sm:mx-8 ${styles[tone] || styles.info}`;
    el.textContent = message;
    el.classList.remove("hidden");
  }

  function createPredictionBadge(prediction) {
    const span = document.createElement("span");
    const isAi = prediction === "AI-Generated";
    span.className = isAi
      ? "inline-flex items-center rounded-md bg-red-100 px-2.5 py-1 font-mono text-xs font-bold text-red-800"
      : "inline-flex items-center rounded-md bg-teal-100 px-2.5 py-1 font-mono text-xs font-bold text-teal-800";
    span.textContent = prediction;
    return span;
  }

  // LocalStorage History Store
  function readStoredHistory() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function writeStoredHistory(items) {
    const trimmed = items.slice(0, MAX_HISTORY_ITEMS);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
    } catch {
      // If storage quota fills up, keep most recent 10 items
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed.slice(0, 10)));
    }
  }

  function computeHistorySummary(allItems) {
    const total = allItems.length;
    const aiCount = allItems.filter((r) => r.prediction === "AI-Generated").length;
    const realCount = allItems.filter((r) => r.prediction === "Real").length;
    const avgMs =
      total > 0
        ? allItems.reduce((acc, r) => acc + Number(r.processing_time_ms || 0), 0) / total
        : 0.0;
    return { total, ai_count: aiCount, real_count: realCount, avg_processing_time_ms: avgMs };
  }

  // Navigation & Sidebar
  function switchTab(tabKey) {
    if (!TAB_META[tabKey]) return;
    state.activeTab = tabKey;

    document.querySelectorAll(".tab-panel").forEach((panel) => panel.classList.add("hidden"));
    const activePanel = $(`panel-${tabKey}`);
    if (activePanel) activePanel.classList.remove("hidden");

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isSelected = btn.dataset.tab === tabKey;
      btn.classList.toggle("nav-item-active", isSelected);
      btn.classList.toggle("nav-item-inactive", !isSelected);
      if (isSelected) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });

    $("page-title").textContent = TAB_META[tabKey].title;
    $("page-subtitle").textContent = TAB_META[tabKey].subtitle;
    closeMobileSidebar();

    if (tabKey === "history") loadHistory();
    if (tabKey === "workflow") renderWorkflowStep(state.activeWorkflowStep);
  }

  function openMobileSidebar() {
    $("app-sidebar").classList.remove("-translate-x-full");
    $("sidebar-backdrop").classList.remove("hidden");
  }

  function closeMobileSidebar() {
    $("app-sidebar").classList.add("-translate-x-full");
    $("sidebar-backdrop").classList.add("hidden");
  }

  // Modal Lightbox
  let lastFocusedBeforeModal = null;

  function openModal(titleText, contentNode) {
    lastFocusedBeforeModal = document.activeElement;
    $("modal-title").textContent = titleText;
    $("modal-body").replaceChildren(contentNode);
    const modal = $("media-modal");
    modal.classList.remove("hidden");
    modal.classList.add("flex");
    document.body.style.overflow = "hidden";
    $("modal-close-btn").focus();
  }

  function closeModal() {
    const modal = $("media-modal");
    if (modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    modal.classList.remove("flex");
    document.body.style.overflow = "";
    if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
      lastFocusedBeforeModal.focus();
      lastFocusedBeforeModal = null;
    }
  }

  function openImageLightbox(title, imgUrl, altText) {
    const wrapper = document.createElement("div");
    wrapper.className = "flex flex-col items-center";
    const img = document.createElement("img");
    img.src = imgUrl;
    img.alt = altText;
    img.className = "max-h-[75vh] w-auto rounded-lg border border-slate-200 bg-white object-contain";
    wrapper.appendChild(img);
    openModal(title, wrapper);
  }

  function openHistoryDetailModal(item) {
    const container = document.createElement("div");
    container.className = "space-y-4";

    const metaGrid = document.createElement("div");
    metaGrid.className = "grid grid-cols-2 gap-3 rounded-lg border border-slate-200 bg-white p-4 text-xs sm:grid-cols-4";
    const metaFields = [
      ["Prediksi", item.prediction],
      ["Confidence", `${Number(item.confidence).toFixed(2)}%`],
      ["Skor f(x)", `${Number(item.decision_score) >= 0 ? "+" : ""}${Number(item.decision_score).toFixed(4)}`],
      ["Waktu Proses", `${Number(item.processing_time_ms).toFixed(1)} ms`],
    ];
    metaFields.forEach(([label, value]) => {
      const box = document.createElement("div");
      const dt = document.createElement("p");
      dt.className = "text-slate-500";
      dt.textContent = label;
      const dd = document.createElement("p");
      dd.className = "mt-0.5 font-mono text-sm font-bold text-slate-900";
      dd.textContent = value;
      box.append(dt, dd);
      metaGrid.appendChild(box);
    });

    const imgGrid = document.createElement("div");
    imgGrid.className = "grid grid-cols-1 gap-4 md:grid-cols-2";

    const origCard = document.createElement("div");
    origCard.className = "rounded-lg border border-slate-200 bg-white p-3";
    const origTitle = document.createElement("p");
    origTitle.className = "mb-2 text-xs font-bold text-slate-700";
    origTitle.textContent = "Gambar Asli";
    const origImg = document.createElement("img");
    origImg.src = item.filepath;
    origImg.alt = `Gambar asli ${item.filename}`;
    origImg.className = "h-64 w-full rounded bg-slate-100 object-contain";
    origCard.append(origTitle, origImg);

    const fftCard = document.createElement("div");
    fftCard.className = "rounded-lg border border-slate-200 bg-white p-3";
    const fftTitle = document.createElement("p");
    fftTitle.className = "mb-2 text-xs font-bold text-slate-700";
    fftTitle.textContent = "Spektrum 2D FFT & Profil Radial";
    const fftImg = document.createElement("img");
    fftImg.src = item.fft_image_path;
    fftImg.alt = `Spektrum FFT ${item.filename}`;
    fftImg.className = "h-64 w-full rounded bg-slate-900 object-contain";
    fftCard.append(fftTitle, fftImg);

    imgGrid.append(origCard, fftCard);
    container.append(metaGrid, imgGrid);
    openModal(`Detail Scan #${item.id}: ${item.filename}`, container);
  }

  // MENU 1: Scanner (Client-side SVM inference)
  function setSelectedFile(file) {
    const errEl = $("scanner-error");
    errEl.classList.add("hidden");
    if (!file) {
      resetScanner();
      return;
    }

    const extOk = /\.(jpg|jpeg|png|webp|bmp)$/i.test(file.name);
    if (!extOk) {
      $("image-input").value = "";
      errEl.textContent = "Format tidak didukung. Pilih gambar JPG, JPEG, PNG, WEBP, atau BMP.";
      errEl.classList.remove("hidden");
      return;
    }
    if (file.size > MAX_CLIENT_UPLOAD_BYTES) {
      $("image-input").value = "";
      errEl.textContent = "Ukuran file melebihi batas maksimum 15 MB.";
      errEl.classList.remove("hidden");
      return;
    }

    if (state.selectedObjectUrl) URL.revokeObjectURL(state.selectedObjectUrl);
    state.selectedFile = file;
    state.selectedObjectUrl = URL.createObjectURL(file);

    const sizeKb = (file.size / 1024).toFixed(1);
    const labelEl = $("selected-file-label");
    labelEl.textContent = `${file.name} (${sizeKb} KB)`;
    labelEl.classList.remove("hidden");

    const origImg = $("original-preview");
    origImg.src = state.selectedObjectUrl;
    origImg.classList.remove("hidden");
    $("original-placeholder").classList.add("hidden");

    $("fft-zoom-trigger").classList.add("hidden");
    $("fft-placeholder").classList.remove("hidden");
    $("result-section").classList.add("hidden");
    $("analyze-btn").disabled = !state.weights;
    $("reset-scanner-btn").disabled = false;
  }

  function resetScanner() {
    if (state.selectedObjectUrl) {
      URL.revokeObjectURL(state.selectedObjectUrl);
      state.selectedObjectUrl = null;
    }
    state.selectedFile = null;
    $("image-input").value = "";
    $("selected-file-label").classList.add("hidden");
    $("original-preview").classList.add("hidden");
    $("original-preview").removeAttribute("src");
    $("original-placeholder").classList.remove("hidden");
    $("fft-zoom-trigger").classList.add("hidden");
    $("fft-preview").removeAttribute("src");
    $("fft-placeholder").classList.remove("hidden");
    $("result-section").classList.add("hidden");
    $("scanner-error").classList.add("hidden");
    $("analyze-btn").disabled = true;
    $("reset-scanner-btn").disabled = true;
  }

  function decodeFileToImage(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Gambar tidak dapat didekode oleh browser. Pastikan file tidak rusak."));
      };
      img.src = url;
    });
  }

  async function runPrediction() {
    if (!state.selectedFile || !state.weights) return;

    const loadingEl = $("scanner-loading");
    const errEl = $("scanner-error");
    errEl.classList.add("hidden");
    loadingEl.classList.remove("hidden");
    loadingEl.classList.add("flex");
    $("analyze-btn").disabled = true;
    $("reset-scanner-btn").disabled = true;
    $("image-input").disabled = true;

    try {
      const t0 = performance.now();
      const imgEl = await decodeFileToImage(state.selectedFile);
      const extracted = window.SvmWebEngine.extractFromImageElement(imgEl);
      const pred = window.SvmWebEngine.predictWithSvm(state.weights, extracted.features);
      const fftDataUrl = window.SvmWebEngine.renderFftChartDataUrl(extracted.magnitude, extracted.radialProfile);
      const thumbDataUrl = window.SvmWebEngine.createThumbnailDataUrl(imgEl, 260);
      const elapsedMs = Math.max(0.1, performance.now() - t0);

      const allItems = readStoredHistory();
      const nextId = allItems.length > 0 ? Math.max(...allItems.map((r) => Number(r.id) || 0)) + 1 : 1;
      const nowStr = new Date().toISOString().replace("T", " ").slice(0, 19);

      const record = {
        id: nextId,
        filename: state.selectedFile.name.slice(0, 120),
        filepath: thumbDataUrl,
        fft_image_path: fftDataUrl,
        prediction: pred.prediction,
        confidence: pred.confidence,
        decision_score: pred.decision_score,
        processing_time_ms: Number(elapsedMs.toFixed(2)),
        created_at: nowStr,
      };

      writeStoredHistory([record, ...allItems]);
      renderPredictionResult({
        record,
        hyperplane: pred,
        probabilities: pred.probabilities,
        features: extracted.featureMap,
      });
      loadHistory();
    } catch (err) {
      errEl.textContent = err.message || "Gagal menganalisis gambar di browser.";
      errEl.classList.remove("hidden");
    } finally {
      loadingEl.classList.add("hidden");
      loadingEl.classList.remove("flex");
      $("image-input").disabled = false;
      $("analyze-btn").disabled = !state.selectedFile || !state.weights;
      $("reset-scanner-btn").disabled = !state.selectedFile;
    }
  }

  function renderPredictionResult(payload) {
    const rec = payload.record;
    const hp = payload.hyperplane;

    const fftImg = $("fft-preview");
    fftImg.src = rec.fft_image_path;
    $("fft-zoom-trigger").classList.remove("hidden");
    $("fft-placeholder").classList.add("hidden");

    const isAi = rec.prediction === "AI-Generated";
    $("res-prediction-label").textContent = rec.prediction;
    const badge = $("res-prediction-badge");
    badge.textContent = isAi ? "AI DETECTED" : "AUTHENTIC REAL";
    badge.className = isAi
      ? "rounded-md bg-red-100 px-3 py-1 font-mono text-xs font-bold uppercase text-red-800"
      : "rounded-md bg-teal-100 px-3 py-1 font-mono text-xs font-bold uppercase text-teal-800";

    const conf = Number(rec.confidence);
    $("res-confidence-text").textContent = `${conf.toFixed(2)}%`;
    const bar = $("res-confidence-bar");
    bar.style.width = `${Math.max(2, Math.min(100, conf))}%`;
    bar.className = `h-full rounded-full transition-all duration-300 ${isAi ? "bg-red-700" : "bg-teal-700"}`;

    const probWrap = $("res-probabilities");
    probWrap.replaceChildren();
    Object.entries(payload.probabilities || {}).forEach(([cls, pct]) => {
      const chip = document.createElement("span");
      chip.className = "rounded bg-slate-100 px-2.5 py-1 text-slate-700";
      chip.textContent = `${cls}: ${Number(pct).toFixed(2)}%`;
      probWrap.appendChild(chip);
    });

    $("res-time").textContent = `${Number(rec.processing_time_ms).toFixed(1)} ms`;
    $("res-record-id").textContent = `#${rec.id}`;

    const activeKernel = state.weights ? String(state.weights.kernel || "rbf").toLowerCase() : "rbf";
    $("res-hyperplane-formula").textContent =
      activeKernel === "linear"
        ? "f(x) = w^T x + b"
        : `f(x) = sum(alpha_i y_i K_${activeKernel}(x_i, x)) + b`;

    const score = Number(hp.decision_score);
    const signStr = score >= 0 ? "+" : "";
    $("res-decision-score").textContent = `${signStr}${score.toFixed(4)}`;
    $("axis-neg-label").textContent = `f(x) < 0 (${hp.negative_class})`;
    $("axis-pos-label").textContent = `f(x) > 0 (${hp.positive_class})`;

    $("res-hyperplane-explanation").textContent =
      score > 0
        ? `Nilai f(x) = ${signStr}${score.toFixed(4)} berada di sisi positif hyperplane (f(x) > 0), memetakan sampel ke kelas ${hp.positive_class}.`
        : score < 0
        ? `Nilai f(x) = ${score.toFixed(4)} berada di sisi negatif hyperplane (f(x) < 0), memetakan sampel ke kelas ${hp.negative_class}.`
        : `Nilai f(x) = 0.0000 berada tepat di batas hyperplane (f(x) = 0), dipetakan ke kelas ${rec.prediction}.`;

    const clamped = Math.max(-3.0, Math.min(3.0, score));
    const pctPos = Math.max(2, Math.min(98, 50 + (clamped / 3.0) * 50));
    const marker = $("hyperplane-marker");
    marker.style.left = `${pctPos}%`;
    marker.className = `absolute top-1/2 h-5 w-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow ${
      isAi ? "bg-red-700" : "bg-teal-700"
    }`;

    $("res-margin-note").textContent =
      hp.margin_zone === "inside_margin"
        ? `Posisi: Di dalam zona Soft Margin (|f(x)| = ${hp.distance_abs} < 1.0). Sampel dekat dengan batas keputusan.`
        : `Posisi: Di luar batas margin (|f(x)| = ${hp.distance_abs} >= 1.0). Sampel terpisah tegas dari hyperplane.`;

    const featGrid = $("res-features-grid");
    featGrid.replaceChildren();
    Object.entries(payload.features || {}).forEach(([name, val]) => {
      const cell = document.createElement("div");
      cell.className = "rounded-lg border border-slate-200 bg-slate-50 p-2.5";
      const kEl = document.createElement("p");
      kEl.className = "truncate font-mono text-[11px] font-semibold text-slate-500";
      kEl.textContent = name;
      const vEl = document.createElement("p");
      vEl.className = "mt-0.5 font-mono text-xs font-bold text-slate-900 tabular-nums";
      vEl.textContent = Number(val).toFixed(3);
      cell.append(kEl, vEl);
      featGrid.appendChild(cell);
    });

    $("result-section").classList.remove("hidden");
  }

  // MENU 2: History (LocalStorage)
  function loadHistory() {
    const allItems = readStoredHistory();
    const sum = computeHistorySummary(allItems);

    $("sidebar-history-count").textContent = String(sum.total);
    $("hist-stat-total").textContent = String(sum.total);
    $("hist-stat-ai").textContent = String(sum.ai_count);
    $("hist-stat-real").textContent = String(sum.real_count);
    $("hist-stat-time").textContent = `${sum.avg_processing_time_ms.toFixed(1)} ms`;

    const filterVal = $("history-filter").value;
    const searchVal = $("history-search").value.trim().toLowerCase();

    const filtered = allItems.filter((item) => {
      if (filterVal !== "all" && item.prediction !== filterVal) return false;
      if (searchVal && !String(item.filename || "").toLowerCase().includes(searchVal)) return false;
      return true;
    });

    state.historyItems = filtered;
    renderHistoryTable(filtered);
  }

  function renderHistoryTable(items) {
    const tbody = $("history-tbody");
    tbody.replaceChildren();

    if (!items.length) {
      $("history-empty").classList.remove("hidden");
      $("history-table-wrap").classList.add("hidden");
      return;
    }

    $("history-empty").classList.add("hidden");
    $("history-table-wrap").classList.remove("hidden");

    items.forEach((item) => {
      const tr = document.createElement("tr");
      tr.className = "hover:bg-slate-50/80";

      const tdThumb = document.createElement("td");
      tdThumb.className = "px-5 py-3";
      const thumbBtn = document.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "block h-12 w-12 overflow-hidden rounded-lg border border-slate-200 bg-slate-100 hover:ring-2 hover:ring-cobalt-600";
      thumbBtn.setAttribute("aria-label", `Lihat detail gambar dan FFT untuk ${item.filename}`);
      thumbBtn.addEventListener("click", () => openHistoryDetailModal(item));
      const img = document.createElement("img");
      img.src = item.filepath;
      img.alt = item.filename;
      img.width = 48;
      img.height = 48;
      img.className = "h-12 w-12 object-cover";
      thumbBtn.appendChild(img);
      tdThumb.appendChild(thumbBtn);

      const tdName = document.createElement("td");
      tdName.className = "max-w-[220px] truncate px-4 py-3 font-medium text-slate-900";
      tdName.title = item.filename;
      tdName.textContent = item.filename;

      const tdPred = document.createElement("td");
      tdPred.className = "px-4 py-3";
      tdPred.appendChild(createPredictionBadge(item.prediction));

      const tdConf = document.createElement("td");
      tdConf.className = "px-4 py-3 font-mono font-semibold text-slate-800 tabular-nums";
      tdConf.textContent = `${Number(item.confidence).toFixed(2)}%`;

      const tdScore = document.createElement("td");
      tdScore.className = "px-4 py-3 font-mono text-xs font-semibold text-slate-700 tabular-nums";
      const scoreNum = Number(item.decision_score);
      tdScore.textContent = `${scoreNum >= 0 ? "+" : ""}${scoreNum.toFixed(4)}`;

      const tdTime = document.createElement("td");
      tdTime.className = "px-4 py-3 text-xs text-slate-600";
      const timeMain = document.createElement("div");
      timeMain.className = "font-mono";
      timeMain.textContent = item.created_at;
      const timeSub = document.createElement("div");
      timeSub.className = "text-[11px] text-slate-600";
      timeSub.textContent = `${Number(item.processing_time_ms).toFixed(1)} ms`;
      tdTime.append(timeMain, timeSub);

      const tdActions = document.createElement("td");
      tdActions.className = "px-5 py-3 text-right";
      const actionWrap = document.createElement("div");
      actionWrap.className = "inline-flex items-center gap-2";

      const detailBtn = document.createElement("button");
      detailBtn.type = "button";
      detailBtn.className = "rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100";
      detailBtn.textContent = "Detail";
      detailBtn.addEventListener("click", () => openHistoryDetailModal(item));

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "rounded-md border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs font-semibold text-red-700 hover:bg-red-100";
      deleteBtn.textContent = "Hapus";
      deleteBtn.addEventListener("click", () => {
        if (!window.confirm(`Hapus riwayat "${item.filename}" (#${item.id})?`)) return;
        const remaining = readStoredHistory().filter((r) => r.id !== item.id);
        writeStoredHistory(remaining);
        loadHistory();
      });

      actionWrap.append(detailBtn, deleteBtn);
      tdActions.appendChild(actionWrap);
      tr.append(tdThumb, tdName, tdPred, tdConf, tdScore, tdTime, tdActions);
      tbody.appendChild(tr);
    });
  }

  // MENU 3: Evaluation Dashboard (Static JSON + PNGs)
  async function loadModelAndMetrics() {
    $("eval-loading").classList.remove("hidden");
    try {
      const [metricsResp, weightsResp] = await Promise.all([
        fetch("./data/metrics.json?v=svm-kaggle-1", { cache: "no-store" }),
        fetch("./data/svm_weights.json?v=svm-kaggle-1", { cache: "no-store" }),
      ]);
      if (!metricsResp.ok || !weightsResp.ok) {
        throw new Error("Gagal memuat data/metrics.json atau data/svm_weights.json.");
      }
      state.metrics = await metricsResp.json();
      state.weights = await weightsResp.json();

      updateSidebarStatus(state.metrics, state.weights);
      renderEvaluationDashboard(state.metrics);
      renderWorkflowStep(state.activeWorkflowStep);
      $("eval-empty").classList.add("hidden");
      $("eval-content").classList.remove("hidden");
      showGlobalAlert("");
      if (state.selectedFile) $("analyze-btn").disabled = false;
    } catch (err) {
      showGlobalAlert(err.message || "Gagal memuat bobot SVM untuk GitHub Pages.", "error");
      $("eval-empty").classList.remove("hidden");
      $("eval-content").classList.add("hidden");
      $("eval-empty-msg").textContent = err.message;
    } finally {
      $("eval-loading").classList.add("hidden");
    }
  }

  function updateSidebarStatus(m, w) {
    $("sidebar-model-dot").className = "h-2.5 w-2.5 rounded-full bg-emerald-400";
    $("sidebar-model-status").textContent = `Siap: SVC (${String(w.kernel).toUpperCase()}, C=${w.C})`;
    $("sidebar-model-meta").textContent = `Acc ${formatPct(m.accuracy)} | SV: ${m.total_support_vectors}`;
  }

  function renderEvaluationDashboard(m) {
    $("eval-context-title").textContent = "Kaggle AI Detection Dataset (malaxmels, ~15 GB)";
    const metaWrap = $("eval-context-meta");
    metaWrap.replaceChildren();
    const ds = m.dataset_summary || {};
    [`Sampel: ${ds.total_samples || 4000}`, `Fitur: ${ds.num_features || 16}`, `CV: ${m.cv_folds || 5}-Fold`, "Client-Side RBF SVM"].forEach((txt) => {
      const span = document.createElement("span");
      span.className = "rounded bg-slate-100 px-2.5 py-1";
      span.textContent = txt;
      metaWrap.appendChild(span);
    });

    $("metric-accuracy").textContent = formatPct(m.accuracy);
    $("metric-precision").textContent = formatPct(m.precision);
    $("metric-recall").textContent = formatPct(m.recall);
    $("metric-f1").textContent = formatPct(m.f1_score);

    const bp = m.best_params || {};
    $("metric-kernel").textContent = String(bp.kernel || "rbf").toUpperCase();
    $("metric-cv-score").textContent = `${m.cv_folds || 5}-Fold CV Accuracy: ${formatPct(m.cv_best_score)}`;
    $("metric-c").textContent = String(bp.C ?? "-");
    $("metric-gamma").textContent = String(bp.gamma ?? "scale");
    $("metric-degree").textContent = `Degree (khusus Poly): d = ${bp.degree ?? 3}`;

    $("metric-sv-total").textContent = String(m.total_support_vectors ?? 0);
    const svPairs = Object.entries(m.support_vectors_by_class || {}).map(([cls, cnt]) => `${cls}: ${cnt}`);
    const ratioNote = m.support_vector_ratio ? ` (${(Number(m.support_vector_ratio) * 100).toFixed(1)}% train)` : "";
    $("metric-sv-detail").textContent = svPairs.join(" | ") + ratioNote;

    renderExperimentTable(m.experiment_table || []);
    renderPlotSlot($("plot-slot-cm"), "./eval/confusion_matrix.png", "Confusion Matrix Model Terbaik");
    renderPlotSlot($("plot-slot-kernel"), "./eval/kernel_comparison.png", "Perbandingan 4 Kernel SVM pada 3 Skenario Split");
    renderPlotSlot($("plot-slot-c"), "./eval/c_tuning.png", "Pengaruh Parameter Regularisasi C (Soft Margin)");
  }

  function renderExperimentTable(rows) {
    const tbody = $("eval-experiment-tbody");
    tbody.replaceChildren();
    const filterText = $("eval-scenario-filter").value;
    const filtered = filterText === "all" ? rows : rows.filter((r) => String(r["Skenario Split"] || "").includes(filterText));

    const maxAcc = filtered.length ? Math.max(...filtered.map((r) => Number(r["Akurasi"] || 0))) : 0;
    filtered.forEach((row) => {
      const acc = Number(row["Akurasi"] || 0);
      const isTop = acc === maxAcc && maxAcc > 0;
      const tr = document.createElement("tr");
      tr.className = isTop ? "bg-cobalt-50/70 font-semibold" : "hover:bg-slate-50";

      const cells = [
        { val: row["Skenario Split"] || "-", cls: "px-6 py-3 text-slate-800" },
        { val: row["Kernel SVM"] || "-", cls: "px-4 py-3 font-mono font-bold text-slate-900" },
        { val: `${formatPct(acc)} (${formatDec(acc)})`, cls: `px-4 py-3 font-mono tabular-nums ${isTop ? "text-cobalt-700 font-bold" : "text-slate-800"}` },
        { val: formatPct(row["Precision"]), cls: "px-4 py-3 font-mono text-slate-700 tabular-nums" },
        { val: formatPct(row["Recall"]), cls: "px-4 py-3 font-mono text-slate-700 tabular-nums" },
        { val: formatPct(row["F1-Score"]), cls: "px-4 py-3 font-mono text-slate-700 tabular-nums" },
        { val: String(row["Jumlah Support Vectors"] ?? "-"), cls: "px-6 py-3 text-right font-mono text-slate-700 tabular-nums" },
      ];
      cells.forEach(({ val, cls }) => {
        const td = document.createElement("td");
        td.className = cls;
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function renderPlotSlot(container, url, title) {
    container.replaceChildren();
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "group relative block w-full overflow-hidden rounded-md";
    btn.setAttribute("aria-label", `Perbesar grafik ${title}`);
    btn.addEventListener("click", () => openImageLightbox(title, url, title));
    const img = document.createElement("img");
    img.src = url;
    img.alt = title;
    img.width = 640;
    img.height = 420;
    img.className = "max-h-64 w-full object-contain transition-transform duration-200 group-hover:scale-[1.02]";
    btn.appendChild(img);
    container.appendChild(btn);
  }

  // MENU 4: Interactive 7-Step Workflow
  function buildWorkflowBar() {
    const bar = $("workflow-steps-bar");
    bar.replaceChildren();
    WORKFLOW_STEPS.forEach((step, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = `wf-tab-${idx}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-controls", "workflow-detail-card");
      btn.className = "wf-step-btn flex flex-col items-start rounded-lg border p-3 text-left transition-colors";
      btn.addEventListener("click", () => renderWorkflowStep(idx));
      btn.addEventListener("keydown", (ev) => {
        let nextIdx = null;
        if (ev.key === "ArrowRight") nextIdx = (idx + 1) % WORKFLOW_STEPS.length;
        else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + WORKFLOW_STEPS.length) % WORKFLOW_STEPS.length;
        else if (ev.key === "Home") nextIdx = 0;
        else if (ev.key === "End") nextIdx = WORKFLOW_STEPS.length - 1;
        if (nextIdx !== null) {
          ev.preventDefault();
          renderWorkflowStep(nextIdx);
          const targetBtn = $(`wf-tab-${nextIdx}`);
          if (targetBtn) targetBtn.focus();
        }
      });

      const numEl = document.createElement("span");
      numEl.className = "font-mono text-xs font-bold";
      numEl.textContent = `STEP 0${step.num}`;
      const nameEl = document.createElement("span");
      nameEl.className = "mt-1 text-xs font-bold leading-snug";
      nameEl.textContent = step.short;
      btn.append(numEl, nameEl);
      bar.appendChild(btn);
    });
  }

  function renderWorkflowStep(index) {
    const clampedIdx = Math.max(0, Math.min(WORKFLOW_STEPS.length - 1, index));
    state.activeWorkflowStep = clampedIdx;
    const step = WORKFLOW_STEPS[clampedIdx];

    document.querySelectorAll(".wf-step-btn").forEach((btn, i) => {
      const isActive = i === clampedIdx;
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      btn.tabIndex = isActive ? 0 : -1;
      btn.className = isActive
        ? "wf-step-btn flex flex-col items-start rounded-lg border border-cobalt-700 bg-cobalt-700 p-3 text-left text-white shadow-sm"
        : "wf-step-btn flex flex-col items-start rounded-lg border border-slate-200 bg-white p-3 text-left text-slate-700 hover:border-cobalt-600 hover:bg-cobalt-50/40";
    });

    $("workflow-detail-card").setAttribute("aria-labelledby", `wf-tab-${clampedIdx}`);
    $("wf-step-badge").textContent = `LANGKAH ${step.num} DARI 7`;
    $("wf-slide-ref").textContent = step.slide;
    $("wf-step-title").textContent = step.title;
    $("wf-step-theory").textContent = step.theory;
    $("wf-step-impl").textContent = step.impl;
    $("wf-step-code").textContent = step.code;
    $("wf-step-live").textContent = step.liveFn(state.metrics);
    $("wf-prev-btn").disabled = clampedIdx === 0;
    $("wf-next-btn").disabled = clampedIdx === WORKFLOW_STEPS.length - 1;
  }

  function bindEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $("open-sidebar-btn").addEventListener("click", openMobileSidebar);
    $("close-sidebar-btn").addEventListener("click", closeMobileSidebar);
    $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

    const input = $("image-input");
    const dropzone = $("dropzone");
    input.addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (file) setSelectedFile(file);
    });
    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        dropzone.classList.add("dropzone-active");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dropzone.addEventListener(evt, (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        dropzone.classList.remove("dropzone-active");
      });
    });
    dropzone.addEventListener("drop", (ev) => {
      const files = ev.dataTransfer && ev.dataTransfer.files;
      if (files && files[0]) setSelectedFile(files[0]);
    });

    $("analyze-btn").addEventListener("click", runPrediction);
    $("reset-scanner-btn").addEventListener("click", resetScanner);
    $("fft-zoom-trigger").addEventListener("click", () => {
      const src = $("fft-preview").getAttribute("src");
      if (src) openImageLightbox("Spektrum 2D FFT & Radial Power Spectrum", src, "Spektrum 2D FFT");
    });

    $("history-filter").addEventListener("change", loadHistory);
    $("history-search").addEventListener("input", loadHistory);
    $("history-clear-btn").addEventListener("click", () => {
      if (!window.confirm("Hapus seluruh riwayat deteksi dari browser LocalStorage?")) return;
      writeStoredHistory([]);
      loadHistory();
    });

    $("eval-scenario-filter").addEventListener("change", () => {
      if (state.metrics) renderExperimentTable(state.metrics.experiment_table || []);
    });

    $("wf-prev-btn").addEventListener("click", () => renderWorkflowStep(state.activeWorkflowStep - 1));
    $("wf-next-btn").addEventListener("click", () => renderWorkflowStep(state.activeWorkflowStep + 1));

    $("modal-close-btn").addEventListener("click", closeModal);
    $("media-modal").addEventListener("click", (ev) => {
      if (ev.target === $("media-modal")) closeModal();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeModal();
        closeMobileSidebar();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    buildWorkflowBar();
    renderWorkflowStep(0);
    bindEvents();
    loadHistory();
    loadModelAndMetrics();
  });
})();
