/* SVM AI Image Detector - Desktop Dashboard Controller */

(() => {
  "use strict";

  const state = {
    activeTab: "scanner",
    selectedFile: null,
    selectedObjectUrl: null,
    lastPrediction: null,
    metricsPayload: null,
    historyItems: [],
    activeWorkflowStep: 0,
    historyRequestSeq: 0,
    evalSortKey: null,
    evalSortDir: "desc",
  };

  const MAX_CLIENT_UPLOAD_BYTES = 15 * 1024 * 1024;

  const TAB_META = {
    scanner: {
      title: "Pemindai gambar AI vs. asli",
      subtitle: "Analisis spektrum 2D FFT dan klasifikasi hyperplane SVM via FastAPI",
    },
    history: {
      title: "Riwayat pemindaian",
      subtitle: "Daftar gambar yang tersimpan di SQLite beserta skor f(x)",
    },
    evaluation: {
      title: "Evaluasi model SVM",
      subtitle: "Perbandingan 3 rasio split, 4 kernel, tuning C, dan jumlah support vector",
    },
    workflow: {
      title: "Alur pemodelan SVM",
      subtitle: "Tujuh tahap pipeline Scikit-Learn dari sampling dataset hingga evaluasi",
    },
  };

  const WORKFLOW_STEPS = [
    {
      num: 1,
      short: "Baca Dataset",
      title: "1. Baca dan Pahami Dataset (15 GB Balanced Sampling)",
      slide: "Slide 20 & Notebook Sel 3-4",
      theory:
        "Dataset Kaggle AI Detection berukuran ~15 GB. Karena training kernel SVM mahal pada dataset sangat besar (Slide 24), dilakukan balanced sampling agar distribusi kelas AI-Generated dan Real seimbang 50:50 sebelum ekstraksi fitur ke Pandas DataFrame.",
      impl:
        "ml/feature_extractor.py mengekstrak 16 fitur numerik per gambar (resize 128x128): 3 fitur 2D FFT, 1 Laplacian Variance, 6 statistik warna BGR, dan 6 statistik warna HSV, lalu ditampilkan .info(), .describe(), pd.unique(), dan value_counts().",
      code:
        "df = pd.DataFrame(data_rows, columns=FEATURE_NAMES)\ndf['Label'] = labels\ndf.info()\nprint(df['Label'].value_counts())",
      liveFn: (m) => {
        if (!m || !m.dataset_summary) return "Jalankan training untuk melihat jumlah sampel aktual.";
        const ds = m.dataset_summary;
        const dist = ds.class_distribution
          ? Object.entries(ds.class_distribution).map(([k, v]) => `${k}: ${v}`).join(" | ")
          : "-";
        return `Total sampel: ${ds.total_samples || "-"} gambar | Fitur: ${ds.num_features || 16} kolom | Distribusi: ${dist}`;
      },
    },
    {
      num: 2,
      short: "Fitur & Target",
      title: "2. Tentukan Fitur Independen (X) dan Target Dependen (y)",
      slide: "Slide 2, 20 & Notebook Sel 5",
      theory:
        "SVM adalah algoritma supervised learning yang mempelajari pasangan fitur numerik X dan label kelas y untuk mencari hyperplane pemisah optimal w^T x + b = 0.",
      impl:
        "Variabel X berisi 16 fitur numerik hasil ekstraksi gambar (FFT_Mean, FFT_Std, FFT_HighFreq, Laplacian_Var, B/G/R Mean-Std, H/S/V Mean-Std), sedangkan y adalah label biner 'AI-Generated' vs 'Real'.",
      code:
        "X = df.iloc[:, :-1].values  # 16 fitur numerik\ny = df['Label'].values      # AI-Generated vs Real",
      liveFn: (m) => {
        if (!m) return "Menunggu metrics.json untuk menampilkan kelas target.";
        const classes = (m.classes || ["AI-Generated", "Real"]).join(" vs ");
        return `Dimensi X: 16 fitur numerik | Kelas y: ${classes}`;
      },
    },
    {
      num: 3,
      short: "Train-Test Split",
      title: "3. Train-Test Split 3 Skenario (Sebelum Scaling)",
      slide: "Slide 20, 25 & Notebook Sel 6",
      theory:
        "Pemisahan data latih dan data uji WAJIB dilakukan sebelum Feature Scaling agar statistik data uji tidak bocor ke proses pelatihan (anti data leakage). Digunakan stratify=y agar proporsi kelas tetap seimbang.",
      impl:
        "Menguji 3 rasio pemisahan konsisten dengan notebook praktikum: Skenario 1 (80%:20%), Skenario 2 (70%:30%), dan Skenario 3 (60%:40%) dengan random_state=42.",
      code:
        "X_train_80, X_test_20, y_train_80, y_test_20 = train_test_split(\n    X, y, test_size=0.2, stratify=y, random_state=42\n)",
      liveFn: (m) => {
        if (!m || !m.dataset_summary) return "3 Skenario: 80:20, 70:30, dan 60:40.";
        const ds = m.dataset_summary;
        return `Skenario utama (80:20) -> Train: ${ds.train_samples_primary || "-"} | Test: ${ds.test_samples_primary || "-"}`;
      },
    },
    {
      num: 4,
      short: "Feature Scaling",
      title: "4. Feature Scaling dengan StandardScaler (Tanpa Data Leakage)",
      slide: "Slide 24, 25 & Notebook Sel 6",
      theory:
        "SVM berbasis jarak dan dot-product sehingga sangat sensitif terhadap perbedaan skala fitur (misal Laplacian Variance bernilai ribuan sementara H_Mean puluhan). StandardScaler mengubah tiap fitur menjadi mean=0 dan std=1.",
      impl:
        "StandardScaler.fit_transform() HANYA dijalankan pada X_train, sedangkan X_test dan gambar baru dari web hanya melalui scaler.transform(). Di dalam GridSearchCV, scaling dibungkus dalam Pipeline per fold.",
      code:
        "scaler = StandardScaler()\nX_train_sc = scaler.fit_transform(X_train)\nX_test_sc  = scaler.transform(X_test)  # Tanpa fit ulang!",
      liveFn: () =>
        "Artefak scaler disimpan di models/scaler.joblib dan dipakai ulang secara konsisten oleh API /api/predict.",
    },
    {
      num: 5,
      short: "Latih SVC & Kernel",
      title: "5. Latih Model SVC, Eksperimen 4 Kernel & Tuning C/Gamma/Degree",
      slide: "Slide 10-19 & Notebook Sel 7-8",
      theory:
        "Soft Margin SVM menggunakan parameter C (penalti slack variable xi) untuk menyeimbangkan lebar margin (2 / ||w||) dan error latih. Kernel Trick (Linear, Poly, RBF, Sigmoid) memetakan pola nonlinier ke ruang fitur lebih tinggi.",
      impl:
        "Membandingkan 4 kernel pada 3 skenario split (12 kombinasi), lalu menjalankan GridSearchCV (5-Fold Stratified CV) untuk mengoptimalkan C in [0.1, 1, 10], kernel, gamma in [scale, auto], dan degree in [2, 3].",
      code:
        "grid = GridSearchCV(\n    Pipeline([('scaler', StandardScaler()), ('svc', SVC(probability=True))]),\n    param_grid, cv=5, scoring='accuracy'\n)",
      liveFn: (m) => {
        if (!m || !m.best_params) return "Menunggu hasil GridSearchCV di models/metrics.json.";
        const bp = m.best_params;
        return `Terbaik -> Kernel: ${String(bp.kernel).toUpperCase()}, C=${bp.C}, Gamma=${bp.gamma}, Degree=${bp.degree} | CV Acc: ${formatPct(m.cv_best_score)}`;
      },
    },
    {
      num: 6,
      short: "Prediksi Testing",
      title: "6. Prediksi Data Testing & Fungsi Keputusan Hyperplane",
      slide: "Slide 4-5, 20 & Notebook Sel 9-10",
      theory:
        "Setiap sampel uji x dievaluasi terhadap hyperplane f(x) = w^T x + b. Tanda f(x) menentukan sisi kelas (f(x) > 0 vs f(x) < 0), sedangkan magnitudo |f(x)| menunjukkan jarak relatif sampel dari batas keputusan.",
      impl:
        "Model terbaik memprediksi X_test_sc serta gambar baru pada Menu Deteksi. Titik data terdekat dengan hyperplane yang menentukan batas keputusan tercatat sebagai Support Vectors.",
      code:
        "y_pred = best_svm.predict(X_test_sc)\nscore  = best_svm.decision_function(x_new_sc)[0]\nprob   = best_svm.predict_proba(x_new_sc).max() * 100",
      liveFn: (m) => {
        if (!m) return "Support Vectors akan tampil setelah model dilatih.";
        const svDetail = Object.entries(m.support_vectors_by_class || {})
          .map(([k, v]) => `${k}: ${v}`)
          .join(", ");
        return `Total Support Vectors: ${m.total_support_vectors || 0} (${svDetail || "-"})`;
      },
    },
    {
      num: 7,
      short: "Evaluasi & Export",
      title: "7. Evaluasi Komprehensif & Export Artefak Web Desktop",
      slide: "Slide 21-22 & Notebook Sel 9-10",
      theory:
        "Evaluasi dilakukan pada data uji yang tidak dilihat saat training menggunakan Accuracy, Precision, Recall, F1-Score, serta Confusion Matrix (TP, TN, FP, FN) agar kualitas generalisasi terukur utuh.",
      impl:
        "Menyimpan svm_model.joblib, scaler.joblib, dan metrics.json di models/ serta confusion_matrix.png, kernel_comparison.png, dan c_tuning.png di static/eval/ untuk ditampilkan langsung pada dashboard ini.",
      code:
        "joblib.dump(best_svm, 'models/svm_model.joblib')\njoblib.dump(scaler, 'models/scaler.joblib')\n# + metrics.json & 3 grafik evaluasi PNG",
      liveFn: (m) => {
        if (!m) return "Belum ada metrik uji yang diekspor.";
        return `Test Acc: ${formatPct(m.accuracy)} | Precision: ${formatPct(m.precision)} | Recall: ${formatPct(m.recall)} | F1: ${formatPct(m.f1_score)}`;
      },
    },
  ];

  // Utility Helpers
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
      el.replaceChildren();
      return;
    }
    const toneClass =
      tone === "error" ? "ts-alert--error" : tone === "info" ? "ts-alert--info" : "ts-alert--warning";
    el.replaceChildren();
    const box = document.createElement("div");
    box.className = `ts-alert ${toneClass}`;
    box.textContent = message;
    el.appendChild(box);
    el.classList.remove("hidden");
  }

  function createStatusIcon(isAi) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.6");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", "h-3.5 w-3.5 shrink-0");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    path.setAttribute("d", isAi ? "M8 3.2L13.6 12.8H2.4L8 3.2ZM8 6.8V9.4M8 11.2H8.01" : "M3.5 8.5L6.5 11.5L12.5 5");
    svg.appendChild(path);
    return svg;
  }

  function createPredictionBadge(prediction) {
    const span = document.createElement("span");
    const isAi = prediction === "AI-Generated";
    span.className = isAi ? "ts-badge--ai" : "ts-badge--real";
    span.append(createStatusIcon(isAi), document.createTextNode(prediction));
    return span;
  }

  function syncGradeToggleUI() {
    const current = document.documentElement.getAttribute("data-grade") === "light" ? "light" : "dark";
    const labelEl = $("grade-toggle-label");
    if (labelEl) {
      labelEl.textContent = current === "light" ? "Mode gelap" : "Mode terang";
    }
    const themeMeta = document.querySelector('meta[name="theme-color"]');
    if (themeMeta) {
      themeMeta.setAttribute("content", current === "light" ? "#fafafa" : "#141415");
    }
  }

  function toggleDisplayGrade() {
    const current = document.documentElement.getAttribute("data-grade") === "light" ? "light" : "dark";
    const next = current === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-grade", next);
    try {
      window.localStorage.setItem("svm_ui_grade_v1", next);
    } catch {
      // Ignore storage errors in restricted contexts
    }
    syncGradeToggleUI();
  }

  // Navigation & Responsive Sidebar (with URL hash deep-linking)
  function switchTab(tabKey, updateHash = true) {
    if (!TAB_META[tabKey]) return;
    state.activeTab = tabKey;

    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.add("hidden");
    });
    const activePanel = $(`panel-${tabKey}`);
    if (activePanel) activePanel.classList.remove("hidden");

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isSelected = btn.dataset.tab === tabKey;
      btn.classList.toggle("nav-item-active", isSelected);
      btn.classList.toggle("nav-item-inactive", !isSelected);
      if (isSelected) {
        btn.setAttribute("aria-current", "page");
      } else {
        btn.removeAttribute("aria-current");
      }
    });

    $("page-title").textContent = TAB_META[tabKey].title;
    $("page-subtitle").textContent = TAB_META[tabKey].subtitle;
    if (updateHash && window.location.hash !== `#${tabKey}`) {
      try {
        window.history.pushState(null, "", `#${tabKey}`);
      } catch {
        // Ignore history restriction on opaque origins
      }
    }
    closeMobileSidebar(false);

    if (tabKey === "history") loadHistory();
    if (tabKey === "evaluation") loadMetrics();
    if (tabKey === "workflow") renderWorkflowStep(state.activeWorkflowStep);
  }

  function openMobileSidebar() {
    $("app-sidebar").classList.remove("-translate-x-full");
    $("sidebar-backdrop").classList.remove("hidden");
    $("open-sidebar-btn").setAttribute("aria-expanded", "true");
    $("close-sidebar-btn").focus();
  }

  function closeMobileSidebar(restoreFocus = false) {
    const wasOpen = !$("sidebar-backdrop").classList.contains("hidden");
    $("app-sidebar").classList.add("-translate-x-full");
    $("sidebar-backdrop").classList.add("hidden");
    $("open-sidebar-btn").setAttribute("aria-expanded", "false");
    if (restoreFocus && wasOpen) {
      $("open-sidebar-btn").focus();
    }
  }

  // Accessible Modal Lightbox
  let lastFocusedBeforeModal = null;

  function openModal(titleText, contentNode) {
    lastFocusedBeforeModal = document.activeElement;
    $("modal-title").textContent = titleText;
    const body = $("modal-body");
    body.replaceChildren(contentNode);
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
    img.className = "ts-plot-frame max-h-[75vh] w-auto object-contain p-2";
    wrapper.appendChild(img);
    openModal(title, wrapper);
  }

  function openHistoryDetailModal(item) {
    const container = document.createElement("div");
    container.className = "space-y-4";

    const metaGrid = document.createElement("div");
    metaGrid.className = "ts-card grid grid-cols-2 gap-3 p-4 text-xs sm:grid-cols-4";
    const metaFields = [
      ["Prediksi", item.prediction],
      ["Confidence", `${Number(item.confidence).toFixed(2)}%`],
      ["f(x) = w^T x + b", `${Number(item.decision_score) >= 0 ? "+" : ""}${Number(item.decision_score).toFixed(4)}`],
      ["Waktu Proses", `${Number(item.processing_time_ms).toFixed(1)} ms`],
    ];
    metaFields.forEach(([label, value]) => {
      const box = document.createElement("div");
      const dt = document.createElement("p");
      dt.className = "ts-muted";
      dt.textContent = label;
      const dd = document.createElement("p");
      dd.className = "ts-ink mt-0.5 font-mono text-sm font-semibold tabular-nums";
      dd.textContent = value;
      box.append(dt, dd);
      metaGrid.appendChild(box);
    });

    const imgGrid = document.createElement("div");
    imgGrid.className = "grid grid-cols-1 gap-4 md:grid-cols-2";

    const origCard = document.createElement("div");
    origCard.className = "ts-card p-3";
    const origTitle = document.createElement("p");
    origTitle.className = "ts-label mb-2";
    origTitle.textContent = "Gambar Asli";
    const origImg = document.createElement("img");
    origImg.src = item.filepath;
    origImg.alt = `Gambar asli ${item.filename}`;
    origImg.className = "ts-stage-spatial h-64 w-full object-contain";
    origCard.append(origTitle, origImg);

    const fftCard = document.createElement("div");
    fftCard.className = "ts-card p-3";
    const fftTitle = document.createElement("p");
    fftTitle.className = "ts-label mb-2";
    fftTitle.textContent = "Spektrum 2D FFT & Profil Radial";
    const fftImg = document.createElement("img");
    fftImg.src = item.fft_image_path;
    fftImg.alt = `Spektrum FFT ${item.filename}`;
    fftImg.className = "ts-stage-fft h-64 w-full object-contain";
    fftCard.append(fftTitle, fftImg);

    imgGrid.append(origCard, fftCard);
    container.append(metaGrid, imgGrid);
    openModal(`Detail Scan #${item.id}: ${item.filename}`, container);
  }

  // MENU 1: Scanner Logic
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

    if (state.selectedObjectUrl) {
      URL.revokeObjectURL(state.selectedObjectUrl);
    }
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

    // Clear previous FFT until analyzed
    $("fft-zoom-trigger").classList.add("hidden");
    $("fft-placeholder").classList.remove("hidden");
    $("result-section").classList.add("hidden");

    $("analyze-btn").disabled = false;
    $("reset-scanner-btn").disabled = false;
  }

  function resetScanner() {
    if (state.selectedObjectUrl) {
      URL.revokeObjectURL(state.selectedObjectUrl);
      state.selectedObjectUrl = null;
    }
    state.selectedFile = null;
    state.lastPrediction = null;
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

  async function runPrediction() {
    if (!state.selectedFile) return;

    const loadingEl = $("scanner-loading");
    const errEl = $("scanner-error");
    errEl.classList.add("hidden");
    loadingEl.classList.remove("hidden");
    loadingEl.classList.add("flex");
    const analyzeBtn = $("analyze-btn");
    analyzeBtn.disabled = true;
    analyzeBtn.setAttribute("aria-busy", "true");
    analyzeBtn.textContent = "Menganalisis...";
    $("reset-scanner-btn").disabled = true;
    $("image-input").disabled = true;

    const formData = new FormData();
    formData.append("file", state.selectedFile);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.success) {
        const msg = data.detail || data.error || `Gagal menganalisis gambar (HTTP ${response.status}).`;
        throw new Error(msg);
      }

      state.lastPrediction = data;
      renderPredictionResult(data);
      // Refresh history badge count silently
      loadHistory(true);
    } catch (err) {
      errEl.textContent = err.message || "Terjadi kesalahan saat menghubungi server.";
      errEl.classList.remove("hidden");
    } finally {
      loadingEl.classList.add("hidden");
      loadingEl.classList.remove("flex");
      $("image-input").disabled = false;
      const analyzeBtn = $("analyze-btn");
      analyzeBtn.removeAttribute("aria-busy");
      analyzeBtn.textContent = "Analisis gambar";
      analyzeBtn.disabled = !state.selectedFile;
      $("reset-scanner-btn").disabled = !state.selectedFile;
    }
  }

  function renderPredictionResult(payload) {
    const rec = payload.record;
    const hp = payload.hyperplane;

    // Update previews with persisted server paths
    const origImg = $("original-preview");
    origImg.src = rec.filepath;
    origImg.classList.remove("hidden");
    $("original-placeholder").classList.add("hidden");

    const fftImg = $("fft-preview");
    fftImg.src = rec.fft_image_path;
    $("fft-zoom-trigger").classList.remove("hidden");
    $("fft-placeholder").classList.add("hidden");

    const isAi = rec.prediction === "AI-Generated";
    $("res-prediction-label").textContent = rec.prediction;
    const badge = $("res-prediction-badge");
    badge.replaceChildren(createStatusIcon(isAi), document.createTextNode(isAi ? "Citra sintetis" : "Citra asli"));
    badge.className = isAi ? "ts-badge--ai" : "ts-badge--real";

    const conf = Number(rec.confidence);
    $("res-confidence-text").textContent = `${conf.toFixed(2)}%`;
    const bar = $("res-confidence-bar");
    bar.style.transform = `scaleX(${Math.max(0.02, Math.min(1, conf / 100))})`;
    bar.className = "ts-progress-fill";
    bar.style.backgroundColor = isAi ? "var(--st-ai-solid)" : "var(--st-real-solid)";

    const probWrap = $("res-probabilities");
    probWrap.replaceChildren();
    Object.entries(payload.probabilities || {}).forEach(([cls, pct]) => {
      const chip = document.createElement("span");
      chip.className = "ts-chip tabular-nums";
      chip.textContent = `${cls}: ${Number(pct).toFixed(2)}%`;
      probWrap.appendChild(chip);
    });

    $("res-time").textContent = `${Number(rec.processing_time_ms).toFixed(1)} ms`;
    $("res-record-id").textContent = `#${rec.id}`;

    // Hyperplane section
    const activeKernel =
      state.metricsPayload && state.metricsPayload.metrics && state.metricsPayload.metrics.best_params
        ? String(state.metricsPayload.metrics.best_params.kernel || "linear").toLowerCase()
        : "linear";
    $("res-hyperplane-formula").textContent =
      activeKernel === "linear"
        ? "f(x) = w^T x + b"
        : `f(x) = sum(alpha_i y_i K_${activeKernel}(x_i, x)) + b`;

    const score = Number(hp.decision_score);
    const signStr = score >= 0 ? "+" : "";
    $("res-decision-score").textContent = `${signStr}${score.toFixed(4)}`;
    $("axis-neg-label").textContent = `f(x) < 0 (${hp.negative_class})`;
    $("axis-pos-label").textContent = `f(x) > 0 (${hp.positive_class})`;

    const sideText =
      score > 0
        ? `Nilai f(x) = ${signStr}${score.toFixed(4)} berada di sisi positif hyperplane (f(x) > 0), memetakan sampel ke kelas ${hp.positive_class}.`
        : score < 0
        ? `Nilai f(x) = ${score.toFixed(4)} berada di sisi negatif hyperplane (f(x) < 0), memetakan sampel ke kelas ${hp.negative_class}.`
        : `Nilai f(x) = 0.0000 berada tepat di batas hyperplane (f(x) = 0), dipetakan ke kelas ${rec.prediction}.`;
    $("res-hyperplane-explanation").textContent = sideText;

    // Map [-3, +3] linearly to [0%, 100%] so +/-1.0 lands precisely on left-1/3 (33.33%) and right-1/3 (66.67%)
    const clamped = Math.max(-3.0, Math.min(3.0, score));
    const pctPos = Math.max(2, Math.min(98, 50 + (clamped / 3.0) * 50));
    const marker = $("hyperplane-marker");
    marker.style.left = `${pctPos}%`;
    marker.className = "absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white";
    marker.style.backgroundColor = isAi ? "var(--st-ai-solid)" : "var(--st-real-solid)";

    $("res-margin-note").textContent =
      hp.margin_zone === "inside_margin"
        ? `Di dalam zona soft margin (|f(x)| = ${hp.distance_abs} < 1.0), dekat batas keputusan`
        : `Di luar zona margin (|f(x)| = ${hp.distance_abs} >= 1.0), terpisah jelas dari hyperplane`;

    // 16 Features Grid
    const featGrid = $("res-features-grid");
    featGrid.replaceChildren();
    Object.entries(payload.features || {}).forEach(([name, val]) => {
      const cell = document.createElement("div");
      cell.className = "ts-feature-cell p-3";
      const kEl = document.createElement("p");
      kEl.className = "ts-muted font-mono text-xs";
      kEl.textContent = name;
      const vEl = document.createElement("p");
      vEl.className = "ts-ink mt-1 font-mono text-sm font-medium tabular-nums";
      vEl.textContent = Number(val).toFixed(3);
      cell.append(kEl, vEl);
      featGrid.appendChild(cell);
    });

    $("result-section").classList.remove("hidden");
  }

  // MENU 2: History Table Logic
  async function loadHistory(silent = false) {
    const reqSeq = ++state.historyRequestSeq;
    const filterVal = $("history-filter").value;
    const searchVal = $("history-search").value.trim();

    if (!silent) {
      $("history-loading").classList.remove("hidden");
      $("history-error").classList.add("hidden");
    }

    const params = new URLSearchParams();
    if (filterVal && filterVal !== "all") params.set("prediction", filterVal);
    if (searchVal) params.set("search", searchVal);

    try {
      const response = await fetch(`/api/history?${params.toString()}`);
      const data = await response.json();
      if (reqSeq !== state.historyRequestSeq) return;
      if (!response.ok || !data.success) {
        throw new Error(data.detail || "Gagal memuat riwayat dari SQLite.");
      }

      state.historyItems = data.items || [];
      const sum = data.summary || {};

      $("sidebar-history-count").textContent = String(sum.total || 0);
      $("hist-stat-total").textContent = String(sum.total || 0);
      $("hist-stat-ai").textContent = String(sum.ai_count || 0);
      $("hist-stat-real").textContent = String(sum.real_count || 0);
      $("hist-stat-time").textContent = `${Number(sum.avg_processing_time_ms || 0).toFixed(1)} ms`;

      renderHistoryTable(state.historyItems);
    } catch (err) {
      if (!silent) {
        $("history-error").textContent = err.message || "Gagal memuat riwayat deteksi.";
        $("history-error").classList.remove("hidden");
      }
    } finally {
      $("history-loading").classList.add("hidden");
    }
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
      tr.className = "ts-table-row";

      // Thumbnail
      const tdThumb = document.createElement("td");
      tdThumb.className = "px-5 py-3";
      const thumbBtn = document.createElement("button");
      thumbBtn.type = "button";
      thumbBtn.className = "ts-stage-spatial group block h-12 w-12 overflow-hidden";
      thumbBtn.setAttribute("aria-label", `Lihat detail gambar dan FFT untuk ${item.filename}`);
      thumbBtn.addEventListener("click", () => openHistoryDetailModal(item));
      const img = document.createElement("img");
      img.src = item.filepath;
      img.alt = item.filename;
      img.width = 48;
      img.height = 48;
      img.className = "ts-zoom-img h-12 w-12 object-cover";
      thumbBtn.appendChild(img);
      tdThumb.appendChild(thumbBtn);

      // Filename
      const tdName = document.createElement("td");
      tdName.className = "ts-ink max-w-[220px] truncate px-4 py-3 font-medium";
      tdName.title = item.filename;
      tdName.textContent = item.filename;

      // Prediction badge
      const tdPred = document.createElement("td");
      tdPred.className = "px-4 py-3";
      tdPred.appendChild(createPredictionBadge(item.prediction));

      // Confidence
      const tdConf = document.createElement("td");
      tdConf.className = "ts-ink px-4 py-3 font-mono font-medium tabular-nums";
      tdConf.textContent = `${Number(item.confidence).toFixed(2)}%`;

      // Hyperplane Score
      const tdScore = document.createElement("td");
      tdScore.className = "ts-ink-soft px-4 py-3 font-mono text-xs tabular-nums";
      const scoreNum = Number(item.decision_score);
      tdScore.textContent = `${scoreNum >= 0 ? "+" : ""}${scoreNum.toFixed(4)}`;

      // Timestamp
      const tdTime = document.createElement("td");
      tdTime.className = "ts-muted px-4 py-3 text-xs";
      const timeMain = document.createElement("div");
      timeMain.className = "font-mono";
      timeMain.textContent = item.created_at;
      const timeSub = document.createElement("div");
      timeSub.className = "ts-muted font-mono text-xs";
      timeSub.textContent = `${Number(item.processing_time_ms).toFixed(1)} ms`;
      tdTime.append(timeMain, timeSub);

      // Actions
      const tdActions = document.createElement("td");
      tdActions.className = "px-5 py-3 text-right";
      const actionWrap = document.createElement("div");
      actionWrap.className = "inline-flex items-center gap-2";

      const detailBtn = document.createElement("button");
      detailBtn.type = "button";
      detailBtn.className = "ts-btn ts-btn--secondary ts-btn--sm";
      detailBtn.textContent = "Detail";
      detailBtn.addEventListener("click", () => openHistoryDetailModal(item));

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "ts-btn ts-btn--danger ts-btn--sm";
      deleteBtn.textContent = "Hapus";
      deleteBtn.addEventListener("click", () => deleteHistoryItem(item.id, item.filename));

      actionWrap.append(detailBtn, deleteBtn);
      tdActions.appendChild(actionWrap);

      tr.append(tdThumb, tdName, tdPred, tdConf, tdScore, tdTime, tdActions);
      tbody.appendChild(tr);
    });
  }

  async function deleteHistoryItem(scanId, filename) {
    const confirmed = window.confirm(`Hapus riwayat deteksi "${filename}" (ID #${scanId}) dari database SQLite?`);
    if (!confirmed) return;

    try {
      const response = await fetch(`/api/history/${scanId}`, { method: "DELETE" });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) {
        throw new Error(data.detail || "Gagal menghapus riwayat.");
      }
      await loadHistory();
    } catch (err) {
      showGlobalAlert(err.message || "Gagal menghapus riwayat.", "error");
    }
  }

  // MENU 3: Evaluation & Metrics Logic
  async function loadMetrics() {
    $("eval-loading").classList.remove("hidden");
    try {
      const response = await fetch("/api/metrics");
      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.detail || "Gagal membaca models/metrics.json.");
      }

      state.metricsPayload = data;
      updateSidebarModelStatus(data);

      if (!data.metrics_ready || !data.metrics) {
        $("eval-empty").classList.remove("hidden");
        $("eval-content").classList.add("hidden");
        $("eval-empty-msg").textContent = data.message || "models/metrics.json belum tersedia.";
      } else {
        $("eval-empty").classList.add("hidden");
        $("eval-content").classList.remove("hidden");
        renderEvaluationDashboard(data.metrics, data.plots || {});
      }

      if (!data.model_ready || !data.scaler_ready) {
        showGlobalAlert(
          "Artefak model SVM (.joblib) belum ditemukan di folder models/. Jalankan 'python ml/train_local_demo.py --seed-demo' atau salin hasil Kaggle Notebook ke models/.",
          "warning"
        );
      } else {
        showGlobalAlert("");
      }

      renderWorkflowStep(state.activeWorkflowStep);
    } catch (err) {
      showGlobalAlert(err.message || "Gagal memeriksa status model.", "error");
      $("eval-empty").classList.remove("hidden");
      $("eval-content").classList.add("hidden");
      $("eval-empty-msg").textContent = err.message || "Gagal memuat evaluasi.";
    } finally {
      $("eval-loading").classList.add("hidden");
    }
  }

  function updateSidebarModelStatus(data) {
    const dot = $("sidebar-model-dot");
    const statusText = $("sidebar-model-status");
    const metaText = $("sidebar-model-meta");
    const headerPill = $("header-mode-pill");

    if (data.model_ready && data.scaler_ready) {
      dot.className = "h-2 w-2 rounded-full";
      dot.style.backgroundColor = "var(--st-real-solid)";
      const bp = data.metrics && data.metrics.best_params ? data.metrics.best_params : null;
      statusText.textContent = bp
        ? `SVC ${String(bp.kernel).toUpperCase()} · C=${bp.C}`
        : "Model SVM aktif";
      metaText.textContent = data.metrics
        ? `Acc ${formatPct(data.metrics.accuracy)} · ${data.metrics.total_support_vectors} SV`
        : "svm_model.joblib";

      const mode = data.metrics ? data.metrics.training_mode : null;
      if (mode) {
        headerPill.textContent = mode === "kaggle" ? "Kaggle 15 GB · FastAPI" : "Demo lokal · FastAPI";
        headerPill.classList.remove("hidden");
      }
    } else {
      dot.className = "h-2 w-2 rounded-full";
      dot.style.backgroundColor = "var(--st-warn-ink)";
      statusText.textContent = "Model belum dilatih";
      metaText.textContent = "Jalankan train_local_demo.py";
      headerPill.classList.add("hidden");
    }
  }

  function renderEvaluationDashboard(m, plots) {
    const modeLabel = m.training_mode === "kaggle" ? "Kaggle AI Detection Dataset (malaxmels)" : "Local Mini Dataset Demo";
    $("eval-context-title").textContent = modeLabel;

    const metaWrap = $("eval-context-meta");
    metaWrap.replaceChildren();
    const ds = m.dataset_summary || {};
    const chips = [
      `${ds.total_samples || "-"} sampel`,
      `${ds.num_features || 16} fitur`,
      `${m.cv_folds || 5}-fold CV`,
    ];
    if (m.training_duration_sec) chips.push(`${m.training_duration_sec}s`);
    chips.forEach((txt) => {
      const span = document.createElement("span");
      span.className = "ts-meta-text";
      span.textContent = txt;
      metaWrap.appendChild(span);
    });

    $("metric-accuracy").textContent = formatPct(m.accuracy);
    $("metric-precision").textContent = formatPct(m.precision);
    $("metric-recall").textContent = formatPct(m.recall);
    $("metric-f1").textContent = formatPct(m.f1_score);

    const bp = m.best_params || {};
    $("metric-kernel").textContent = String(bp.kernel || "-").toUpperCase();
    $("metric-cv-score").textContent =
      m.cv_best_score !== null && m.cv_best_score !== undefined
        ? `${m.cv_folds || 5}-Fold CV Accuracy: ${formatPct(m.cv_best_score)}`
        : "Dipilih melalui GridSearchCV";
    $("metric-c").textContent = String(bp.C ?? "-");
    $("metric-gamma").textContent = String(bp.gamma ?? "scale");
    $("metric-degree").textContent =
      String(bp.kernel).toLowerCase() === "poly"
        ? `Degree aktif (Poly): d = ${bp.degree}`
        : `Degree (khusus Poly): d = ${bp.degree ?? 3}`;

    $("metric-sv-total").textContent = String(m.total_support_vectors ?? 0);
    const svPairs = Object.entries(m.support_vectors_by_class || {}).map(([cls, cnt]) => `${cls}: ${cnt}`);
    const ratioNote =
      m.support_vector_ratio !== null && m.support_vector_ratio !== undefined
        ? ` (${(Number(m.support_vector_ratio) * 100).toFixed(1)}% train)`
        : "";
    $("metric-sv-detail").textContent = (svPairs.length ? svPairs.join(" | ") : "-") + ratioNote;

    renderExperimentTable(m.experiment_table || []);
    renderPlotSlot($("plot-slot-cm"), plots.confusion_matrix, "Confusion Matrix Model Terbaik");
    renderPlotSlot($("plot-slot-kernel"), plots.kernel_comparison, "Perbandingan 4 Kernel SVM pada 3 Skenario Split");
    renderPlotSlot($("plot-slot-c"), plots.c_tuning, "Pengaruh Parameter Regularisasi C (Soft Margin)");
  }

  function renderExperimentTable(rows) {
    const tbody = $("eval-experiment-tbody");
    tbody.replaceChildren();

    const filterText = $("eval-scenario-filter").value;
    let filtered =
      filterText === "all"
        ? [...rows]
        : rows.filter((r) => String(r["Skenario Split"] || "").includes(filterText));

    if (state.evalSortKey) {
      const key = state.evalSortKey;
      const dir = state.evalSortDir === "asc" ? 1 : -1;
      filtered.sort((a, b) => (Number(a[key] || 0) - Number(b[key] || 0)) * dir);
    }

    document.querySelectorAll(".ts-table-sort-btn").forEach((btn) => {
      const th = btn.closest("th");
      const ind = btn.querySelector(".ts-sort-ind");
      const active = btn.dataset.sortKey === state.evalSortKey;
      btn.setAttribute("data-active", active ? "true" : "false");
      if (th) th.setAttribute("aria-sort", active ? (state.evalSortDir === "asc" ? "ascending" : "descending") : "none");
      if (ind) ind.textContent = active ? (state.evalSortDir === "asc" ? "↑" : "↓") : "↕";
    });

    if (!filtered.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "ts-muted px-6 py-6 text-center text-sm";
      td.textContent = "Tidak ada data eksperimen untuk skenario yang dipilih.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    const maxAcc = Math.max(...filtered.map((r) => Number(r["Akurasi"] || 0)));

    filtered.forEach((row) => {
      const acc = Number(row["Akurasi"] || 0);
      const isTop = acc === maxAcc && maxAcc > 0;
      const tr = document.createElement("tr");
      tr.className = isTop ? "ts-table-row--top" : "ts-table-row";

      const cells = [
        { val: row["Skenario Split"] || "-", cls: "ts-ink-soft px-6 py-3" },
        { val: row["Kernel SVM"] || "-", cls: "ts-ink px-4 py-3 font-mono font-medium" },
        { val: `${formatPct(acc)} (${formatDec(acc)})`, cls: `px-4 py-3 font-mono tabular-nums ${isTop ? "ts-accent-text font-medium" : "ts-ink"}` },
        { val: row["Precision"] !== undefined ? formatPct(row["Precision"]) : "-", cls: "ts-ink-soft px-4 py-3 font-mono tabular-nums" },
        { val: row["Recall"] !== undefined ? formatPct(row["Recall"]) : "-", cls: "ts-ink-soft px-4 py-3 font-mono tabular-nums" },
        { val: row["F1-Score"] !== undefined ? formatPct(row["F1-Score"]) : "-", cls: "ts-ink-soft px-4 py-3 font-mono tabular-nums" },
        { val: String(row["Jumlah Support Vectors"] ?? "-"), cls: "ts-ink-soft px-6 py-3 text-right font-mono tabular-nums" },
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

  function renderPlotSlot(container, plotInfo, title) {
    container.replaceChildren();
    if (!plotInfo || !plotInfo.exists || !plotInfo.url) {
      const placeholder = document.createElement("div");
      placeholder.className = "px-4 py-6 text-center text-xs text-neutral-600";
      placeholder.textContent = `Grafik ${plotInfo ? plotInfo.filename : ""} belum tersedia di static/eval/.`;
      container.appendChild(placeholder);
      return;
    }

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "group relative block w-full overflow-hidden rounded-[4px]";
    btn.setAttribute("aria-label", `Perbesar grafik ${title}`);
    btn.addEventListener("click", () => openImageLightbox(title, plotInfo.url, title));

    const img = document.createElement("img");
    img.src = plotInfo.url;
    img.alt = title;
    img.loading = "lazy";
    img.width = 640;
    img.height = 420;
    img.className = "ts-zoom-img max-h-60 w-full object-contain";
    btn.appendChild(img);
    container.appendChild(btn);
  }

  // MENU 4: Interactive 7-Step SVM Workflow
  function buildWorkflowBar() {
    const bar = $("workflow-steps-bar");
    bar.replaceChildren();
    WORKFLOW_STEPS.forEach((step, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = `wf-tab-${idx}`;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-controls", "workflow-detail-card");
      btn.dataset.stepIndex = String(idx);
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
      numEl.className = "ts-wf-num ts-muted font-mono text-xs";
      numEl.textContent = `0${step.num}`;

      const nameEl = document.createElement("span");
      nameEl.className = "mt-1 text-xs font-medium leading-snug";
      nameEl.textContent = step.short;

      btn.append(numEl, nameEl);
      bar.appendChild(btn);
    });
  }

  function renderWorkflowStep(index) {
    const clampedIdx = Math.max(0, Math.min(WORKFLOW_STEPS.length - 1, index));
    state.activeWorkflowStep = clampedIdx;
    const step = WORKFLOW_STEPS[clampedIdx];
    const metrics = state.metricsPayload ? state.metricsPayload.metrics : null;

    document.querySelectorAll(".wf-step-btn").forEach((btn, i) => {
      const isActive = i === clampedIdx;
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      btn.tabIndex = isActive ? 0 : -1;
      btn.className = isActive
        ? "wf-step-btn ts-wf-btn ts-wf-btn--active flex flex-col items-start p-3 text-left"
        : "wf-step-btn ts-wf-btn flex flex-col items-start p-3 text-left";
    });
    $("workflow-detail-card").setAttribute("aria-labelledby", `wf-tab-${clampedIdx}`);

    $("wf-step-badge").textContent = `Tahap ${step.num} dari 7`;
    $("wf-slide-ref").textContent = step.slide;
    $("wf-step-title").textContent = step.title;
    $("wf-step-theory").textContent = step.theory;
    $("wf-step-impl").textContent = step.impl;
    $("wf-step-code").textContent = step.code;
    $("wf-step-live").textContent = step.liveFn(metrics);

    $("wf-prev-btn").disabled = clampedIdx === 0;
    $("wf-next-btn").disabled = clampedIdx === WORKFLOW_STEPS.length - 1;
  }

  // Event Wiring
  function bindEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("open-sidebar-btn").addEventListener("click", openMobileSidebar);
    $("close-sidebar-btn").addEventListener("click", () => closeMobileSidebar(true));
    $("sidebar-backdrop").addEventListener("click", () => closeMobileSidebar(true));
    const gradeBtn = $("grade-toggle-btn");
    if (gradeBtn) gradeBtn.addEventListener("click", toggleDisplayGrade);
    const goScannerBtn = $("history-go-scanner-btn");
    if (goScannerBtn) goScannerBtn.addEventListener("click", () => switchTab("scanner"));

    document.querySelectorAll(".ts-table-sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.sortKey;
        if (state.evalSortKey === key) {
          state.evalSortDir = state.evalSortDir === "desc" ? "asc" : "desc";
        } else {
          state.evalSortKey = key;
          state.evalSortDir = "desc";
        }
        if (state.metricsPayload && state.metricsPayload.metrics) {
          renderExperimentTable(state.metricsPayload.metrics.experiment_table || []);
        }
      });
    });

    window.addEventListener("hashchange", () => {
      const hashTab = window.location.hash.replace(/^#/, "");
      if (TAB_META[hashTab] && hashTab !== state.activeTab) {
        switchTab(hashTab, false);
      }
    });

    $("refresh-all-btn").addEventListener("click", async () => {
      await Promise.all([loadMetrics(), loadHistory()]);
    });

    // Dropzone & File Input
    const input = $("image-input");
    const dropzone = $("dropzone");

    input.addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (file) setSelectedFile(file);
    });

    ["dragenter", "dragover"].forEach((evtName) => {
      dropzone.addEventListener(evtName, (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        dropzone.classList.add("dropzone-active");
      });
    });

    ["dragleave", "drop"].forEach((evtName) => {
      dropzone.addEventListener(evtName, (ev) => {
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

    // History filters
    $("history-filter").addEventListener("change", () => loadHistory());
    let searchTimer = null;
    $("history-search").addEventListener("input", () => {
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(() => loadHistory(), 220);
    });
    $("history-reload-btn").addEventListener("click", () => loadHistory());

    // Evaluation filter
    $("eval-scenario-filter").addEventListener("change", () => {
      if (state.metricsPayload && state.metricsPayload.metrics) {
        renderExperimentTable(state.metricsPayload.metrics.experiment_table || []);
      }
    });

    // Workflow step nav
    $("wf-prev-btn").addEventListener("click", () => renderWorkflowStep(state.activeWorkflowStep - 1));
    $("wf-next-btn").addEventListener("click", () => renderWorkflowStep(state.activeWorkflowStep + 1));

    // Modal controls & Escape key
    $("modal-close-btn").addEventListener("click", closeModal);
    $("media-modal").addEventListener("click", (ev) => {
      if (ev.target === $("media-modal")) closeModal();
    });
    document.addEventListener("keydown", (ev) => {
      const modal = $("media-modal");
      if (ev.key === "Escape") {
        closeModal();
        closeMobileSidebar(true);
        return;
      }
      if (ev.key === "Tab" && modal && !modal.classList.contains("hidden")) {
        const focusables = Array.from(
          modal.querySelectorAll('button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), [tabindex]:not([tabindex="-1"])')
        );
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (ev.shiftKey && document.activeElement === first) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && document.activeElement === last) {
          ev.preventDefault();
          first.focus();
        }
      }
    });
  }

  // Bootstrap
  document.addEventListener("DOMContentLoaded", () => {
    syncGradeToggleUI();
    buildWorkflowBar();
    renderWorkflowStep(0);
    bindEvents();
    const initialHash = window.location.hash.replace(/^#/, "");
    if (TAB_META[initialHash]) switchTab(initialHash, false);
    loadMetrics();
    loadHistory(true);
  });
})();
