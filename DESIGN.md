# DESIGN.md: SVM Image Detector

## Design Read
Reading this as: Aplikasi forensik citra dan presentasi Machine Learning (SVM + 2D FFT) untuk mahasiswa dan dosen, dengan bahasa visual instrumen laboratorium optik (mode gelap default) dan monograf cetak (mode terang proyektor), dial **ENERGY 1 / RHYTHM 2 / MOTION 1**.

## Identity & Direction
- **Product:** Detektor gambar AI-Generated vs. Real berbasis Support Vector Machine (RBF, 2.125 support vector) dan analisis spektrum 2D FFT (16 fitur) pada dataset Kaggle 15 GB.
- **Dial:** `ENERGY 1` (tenang dan analitis), `RHYTHM 2` (struktur konsisten dengan variasi asimetris di panel hasil 5:7 dan ringkasan evaluasi 5:7), `MOTION 1` (umpan balik hover/press dan masuk modal 180ms tanpa animasi scroll atau loop dekoratif).
- **Identity Motif:** Garis keputusan hyperplane dan zona soft margin `[-1, +1]`, hadir konsisten pada logo datar 1-warna di sidebar, titik status model aktif, dan skala keputusan `f(x)` di Pemindai.

## One-Line Decision Log (R-31)
- **Palette:** Obsidian hangat (`#111214`, `#141517`, `#1b1d20`, `#24272c`) untuk meredam silau di sekitar spektrum 2D FFT, kertas arsip (`#f3f1ea`, `#faf9f5`, `#ffffff`, `#efede6`) untuk proyektor ruang terang, dan satu aksen **Spectrometer Amber** (`#e5a93c` gelap / `#9a4d09` terang) yang diambil langsung dari puncak spektrum Inferno 2D FFT; seluruh pasangan warna memenuhi WCAG AA >= 5.21:1.
- **Typography:** `Host Grotesk` untuk UI yang ringkas dan jernih dipasangkan dengan `IBM Plex Mono` untuk angka tabular, rumus kernel, dan skor hyperplane agar terhindar dari font mono default AI (`R-06`).
- **Layout:** Sidebar navigasi sticky `256px` memisahkan 4 tahap kerja (Pemindai, Riwayat, Evaluasi SVM, Alur model), sementara area konten memakai grid asimetris 5:7 untuk hasil prediksi dan ringkasan evaluasi agar metrik utama langsung menonjol (`R-05`, `R-14`).
- **Spacing & Radii:** Skala kelipatan `4px` dengan nested radius `6 / 8 / 12 / 16px` untuk membedakan tag, tombol/input, kartu, dan modal secara hierarkis (`R-11`).
- **Icons & Visuals:** Hanya ikon geometris `16px` stroke `1.5` yang relevan dengan fungsi (tanpa emoji atau ikon AI dekoratif); kanvas 2D FFT dan 3 grafik Matplotlib menjadi satu-satunya momen visual berwarna di layar (`R-04`, `R-22`).
- **Dark & Light Modes:** Mode gelap menjadi default karena instrumen spektral bekerja lebih nyaman saat memeriksa citra dan heatmap frekuensi, disertai tombol switch 1-klik ke mode terang proyektor yang diverifikasi penuh (`R-21`, `R-34`).
