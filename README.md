# SVM AI Image Detector (AI-Generated vs. Real)

**Live Demo (GitHub Pages):** https://admsss.github.io/svm-ai-image-detector/  
**Repository:** https://github.com/ADMSSS/svm-ai-image-detector

Aplikasi web desktop lokal berbasis **FastAPI + Scikit-Learn (Support Vector Machine) + SQLite** untuk mendeteksi gambar **AI-Generated** vs. **Real (Asli)** menggunakan dataset Kaggle **[AI Detection Dataset (`malaxmels/ai-detection-dataset`, ~15 GB)](https://www.kaggle.com/datasets/malaxmels/ai-detection-dataset)**.

Dirancang khusus untuk presentasi mata kuliah **Machine Learning** dengan visualisasi langsung atas seluruh konsep inti SVM:
- **Hyperplane & Decision Function**: $f(x) = w^T x + b$ (tanda $f(x) > 0$ vs $f(x) < 0$ dan posisi terhadap margin $[-1, +1]$)
- **Support Vectors**: jumlah total, rasio terhadap data latih, dan rincian per kelas (`n_support_`)
- **Soft Margin & Parameter $C$**: analisis trade-off penalti error vs lebar margin ($C \in \{0.1, 1.0, 10.0\}$)
- **Kernel Trick**: eksperimen 4 fungsi kernel (**Linear**, **Polynomial**, **RBF/Gaussian**, **Sigmoid**) + parameter **Gamma ($\gamma$)** & **Degree ($d$)** via `GridSearchCV` (5-Fold Stratified CV)
- **Anti Data Leakage**: pemisahan Train-Test (`80:20`, `70:30`, `60:40`) dilakukan **sebelum** `StandardScaler` (`fit_transform` khusus train, `transform` pada test & data baru)
- **Evaluasi Lengkap**: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, grafik perbandingan kernel, dan grafik tuning $C$.

---

## Struktur Folder Proyek

```text
ai-detector-15gb/
├── app.py                          # Server utama FastAPI & REST API
├── database.py                     # Inisialisasi & CRUD SQLite (tabel scan_history)
├── requirements.txt                # Dependensi Python
├── SVM_AI_Image_Detection.ipynb    # Notebook Kaggle/Jupyter siap pakai (Sel 1-10)
├── ml/
│   ├── feature_extractor.py        # Ekstraksi 16 fitur (2D FFT, Laplacian, BGR, HSV) + plot FFT
│   ├── eval_plots.py               # Generator grafik confusion_matrix, kernel_comparison, c_tuning
│   ├── svm_pipeline.py             # Core pipeline 7 langkah SVM bebas data leakage
│   ├── model_store.py              # Loader artefak .joblib & metrics.json (auto-reload)
│   ├── train_kaggle.py             # Training lengkap (MAX_SAMPLES_PER_CLASS = 2000 -> 4.000 gambar)
│   └── train_local_demo.py         # Training cepat untuk demo live di depan dosen
├── models/                         # svm_model.joblib, scaler.joblib, metrics.json
├── mini_dataset/                   # Folder ai/ dan real/ untuk demo training lokal
├── static/
│   ├── uploads/                    # Gambar yang diunggah user
│   ├── eval/                       # confusion_matrix.png, kernel_comparison.png, c_tuning.png, fft_preview_*.png
│   └── js/main.js                  # Controller dashboard Vanilla JS
├── templates/
│   └── index.html                  # Dashboard desktop 4 menu (Tailwind CSS CDN)
└── tests/                          # Unit & integration tests (pytest)
```

---

## Cara Instalasi

### 1. Buat & Aktifkan Virtual Environment (Disarankan)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Cara Melatih Model SVM

### Opsi A: Demo Cepat Lokal di Laptop (Untuk Presentasi Live)

1. Masukkan contoh gambar ke folder `mini_dataset/ai/` dan `mini_dataset/real/` (atau gunakan flag `--seed-demo` untuk membuat sampel sintetis demo secara otomatis).
2. Jalankan:
```powershell
python ml/train_local_demo.py --seed-demo
```
Atau jika sudah menaruh gambar asli ke `mini_dataset/ai` dan `mini_dataset/real`:
```powershell
python ml/train_local_demo.py
```

Skrip ini otomatis menghasilkan:
- `models/svm_model.joblib`
- `models/scaler.joblib`
- `models/metrics.json`
- `static/eval/confusion_matrix.png`
- `static/eval/kernel_comparison.png`
- `static/eval/c_tuning.png`

### Opsi B: Training Penuh di Kaggle Notebook (Dataset 15 GB)

1. Unggah `SVM_AI_Image_Detection.ipynb` ke Kaggle Notebook dengan dataset `malaxmels/ai-detection-dataset`.
2. Sesuaikan `AI_DIR` dan `REAL_DIR` pada Sel `READ DATASET` lalu jalankan seluruh sel (atau jalankan `python ml/train_kaggle.py --data-dir /kaggle/input/ai-detection-dataset` jika di environment terminal).
3. Unduh file output dari Kaggle lalu salin ke proyek lokal:
   - `svm_model.joblib`, `scaler.joblib`, `metrics.json` -> ke folder `models/`
   - `confusion_matrix.png`, `kernel_comparison.png`, `c_tuning.png` -> ke folder `static/eval/`

> **Catatan Kompatibilitas:** `extract_features()` di `SVM_AI_Image_Detection.ipynb` dan `ml/feature_extractor.py` identik 100% (16 fitur numerik pada ukuran 128×128), sehingga model `.joblib` dari Kaggle langsung bisa dipakai oleh web lokal tanpa mengubah kode apa pun.

---

## Cara Menjalankan Server Lokal (Antigravity IDE / PowerShell)

Cara paling cepat (otomatis memakai `.venv`):

```powershell
.\run_app.ps1
```

Atau manual:

```powershell
.\.venv\Scripts\uvicorn.exe app:app --reload
```

Buka browser dan akses:
- Dashboard Desktop: `http://127.0.0.1:8000`
- Dokumentasi Interaktif API (Swagger): `http://127.0.0.1:8000/docs`

### Refit Native Lokal dari `models/kaggle_features.csv`

Jika ingin melatih ulang model 4.000 sampel Kaggle secara lokal (native dengan versi `scikit-learn` di `.venv`, selesai dalam <1 menit tanpa perlu mengunduh ulang 15 GB gambar):

```powershell
.\.venv\Scripts\python.exe -m ml.train_kaggle --features-csv models\kaggle_features.csv
```

---

## Ringkasan REST API

| Method | Endpoint | Fungsi |
|--------|----------|--------|
| `GET` | `/` | Menampilkan Dashboard Desktop (4 Menu Utama) |
| `GET` | `/api/health` | Status server dan ketersediaan artefak model |
| `POST` | `/api/predict` | Upload gambar -> 16 fitur + 2D FFT -> StandardScaler -> SVC (`prediction`, `confidence`, `decision_score`) -> simpan ke SQLite |
| `GET` | `/api/history` | Ambil daftar riwayat scan (`?prediction=AI-Generated|Real|all&search=...`) + statistik ringkas |
| `DELETE` | `/api/history/{id}` | Hapus riwayat dari SQLite beserta file gambar upload & FFT terkait |
| `GET` | `/api/metrics` | Ambil `models/metrics.json` dan status 3 grafik evaluasi di `static/eval/` |

---

## Menjalankan Automated Tests

```powershell
pytest -v
```

---

## Deploy ke GitHub (GitHub Pages + GitHub Actions + Render/Docker)

Proyek ini mendukung **2 mode deploy langsung dari GitHub**:

### Opsi 1: GitHub Pages (100% Gratis, Tanpa Backend, Selalu Aktif)
Folder `docs/` berisi versi aplikasi web statis dengan **mesin 2D FFT + RBF SVM (`2.125` Support Vectors) yang berjalan langsung di browser** (`docs/js/svm-engine.js` + `docs/data/svm_weights.json`), serta 3 grafik evaluasi asli Kaggle dan riwayat browser (`LocalStorage`).

1. Buat repository kosong baru di GitHub (contoh: `ADMSSS/svm-ai-image-detector`).
2. Hubungkan dan push proyek ini dari terminal Antigravity IDE:
   ```powershell
   git remote add origin https://github.com/ADMSSS/svm-ai-image-detector.git
   git push -u origin main
   ```
3. Buka repository di GitHub -> **Settings** -> **Pages**:
   - **Source**: pilih **GitHub Actions** *(otomatis dijalankan oleh `.github/workflows/deploy-pages.yml`)*, atau pilih **Deploy from a branch** -> `main` -> `/docs`.
4. Tunggu ~1 menit, lalu buka link live aplikasimu di `https://admsss.github.io/svm-ai-image-detector/`.

*(Jika melatih ulang model di masa depan, cukup jalankan `python -m ml.export_web_model` untuk memperbarui `docs/data/` dan `docs/eval/` sebelum `git push`.)*

### Opsi 2: Deploy Full-Stack FastAPI + SQLite via Render / Docker
File `Dockerfile` dan `render.yaml` sudah tersedia. Cukup hubungkan repository GitHub ke [Render.com](https://render.com) (**New -> Blueprint**), maka Render akan otomatis membangun container Python 3.12 dan melatih artefak `.joblib` native dari `models/kaggle_features.csv`.
