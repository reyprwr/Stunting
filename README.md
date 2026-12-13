# CURE & IndoBERT-RCNN for Child Stunting Analytics

Platform penelitian terintegrasi untuk klasterisasi dan pelabelan otomatis (*auto-labeling*) status stunting balita di Indonesia menggunakan algoritma **CURE (*Clustering Using Representatives*)** dan arsitektur neural **IndoBERT + RCNN** (`indobenchmark/indobert-base-p1` + BiLSTM + 1D-CNN), diselaraskan dengan standar **Permenkes RI No. 2 Tahun 2020** dan **WHO Child Growth Standards 2006**.

Repositori utama: **https://github.com/reyprwr/Stunting.git**

---

## 1. Gambaran Umum & Alur Penelitian

Sistem memadukan pembelajaran tak terawasi (*unsupervised*) untuk pengelompokan pola antropometri dengan klasifikasi teks kontekstual berbahasa Indonesia untuk pelabelan otomatis:

1. **Praproses & Anonimisasi Data (`pipeline.py`, `research/prepare_data.py`)**:
   - Menghapus atribut identitas pribadi (`Nama`, `NIK`, alamat, nama orang tua) sebelum analisis sesuai prinsip **UU No. 27 Tahun 2022 (PDP)**.
   - Memvalidasi kelengkapan kolom wajib (`JK`, `Berat`, `Tinggi`, `ZS TB/U`, `ZS BB/U`, `ZS BB/TB`, serta `Usia` atau `Tgl Lahir`), rentang biologis wajar, dan flag WHO.
2. **Klasterisasi Numerik dengan CURE (`cure.py`)**:
   - Mengelompokkan data balita berdasarkan fitur terstandarisasi $[HAZ, WAZ, WHZ, \text{usia}/60]$ menggunakan sampel acak, pemilihan $c$ titik representatif (*farthest-first*), dan faktor penyusutan $\alpha$, lalu melabeli seluruh data ke titik representatif terdekat.
   - Menghasilkan pengenal klaster numerik internal `CURE_Cluster_ID` (`0`, `1`, `2`, ..., atau `-1` jika data tidak lengkap).
3. **Auto-Labeling & Pelabelan Semantik Klaster (`indobert_rcnn.py`)**:
   - Setiap rekam antropometri disusun menjadi catatan naratif berbahasa Indonesia tanpa kata kunci label status gizi.
   - Model **IndoBERT + RCNN** menghitung distribusi probabilitas posterior 7 kelas status gizi per balita:
     `STUNTING_BERAT_KOMORBID`, `STUNTING_KRONIS`, `STUNTING_SEDANG`, `GIZI_BURUK_AKUT`, `GIZI_KURANG_RISIKO`, `NORMAL_OPTIMAL`, dan `RISIKO_GIZI_LEBIH`.
   - **Konsensus Klaster**: Label semantik setiap klaster `CURE_Cluster_Label` ditentukan berdasarkan rata-rata probabilitas posterior tertinggi anggota-anggotanya:
     $$\bar{P}(c \mid C_j) = \frac{1}{|C_j|} \sum_{i \in C_j} P(c \mid \text{text}_i), \qquad \hat{c}_j = \arg\max_c \bar{P}(c \mid C_j)$$
   - Sistem memisahkan secara tegas `CURE_Cluster_ID`, `CURE_Cluster_Label` (label klaster agregat), dan `IndoBERT_Record_Prediksi` (prediksi per anak).

### Diskrepansi Metodologis yang Diselaraskan
Dalam literatur rancangan terdapat dua kemungkinan urutan integrasi:
- **Interpretasi A (CURE dahulu $\to$ IndoBERT kemudian)**: CURE membentuk partisi geometri alami dari z-score antropometri tanpa supervisi, lalu IndoBERT-RCNN memprediksi catatan tiap anggota dan memberi label semantik klaster melalui konsensus probabilitas.
- **Interpretasi B (IndoBERT embeddings dahulu $\to$ CURE kemudian)**: IndoBERT mengekstraksi representasi vektor teks terlebih dahulu sebelum digabung ke klasterisasi.

Implementasi ini memakai **Interpretasi A** sebagai alur utama (`processing_sequence=["cure", "indobert"]`) agar geometri klaster tetap murni berbasis indikator antropometri Permenkes/WHO sementara IndoBERT berperan sebagai *automatic cluster labeler* sekaligus prediktor individual.

---

## 2. Struktur Modul Proyek

```text
├── app.py                     # Server Flask (port 5000): API /api/analyze, /api/health, UI templates/, sanitasi PII
├── cure.py                    # Implementasi CURE (NumPy distance matrix, farthest-first reps, shrink factor, save/load JSON)
├── indobert_rcnn.py           # PyTorch IndoBERT + BiLSTM + Conv1D + masked max-pooling, stratified split, train & inferensi
├── pipeline.py                # Pipeline multi-sheet Excel, validasi non-destruktif, catatan naratif, konsensus klaster, ekspor
├── evaluation.py              # Metrik klasterisasi (Silhouette, DBI, CHI, Purity) & klasifikasi (F1 makro, MCC, biner stunting)
├── templates/                 # Halaman HTML fallback bawaan Flask (http://localhost:5000)
├── app/                       # Antarmuka web utama Next.js App Router (http://localhost:3000)
│   ├── page.tsx               # Halaman SPA unggah Excel, pengaturan parameter CURE, dasbor klaster, tabel & ekspor
│   ├── layout.tsx             # Layout root aplikasi
│   └── globals.css            # Styling Tailwind CSS
├── lib/                       # Pipeline client-side & klien inferensi opsional
│   ├── cure.ts                # Port algoritma CURE di TypeScript
│   ├── stunting-pipeline.ts   # Praproses, validasi & interpretasi klaster di browser
│   ├── analysis.worker.ts     # Web Worker agar browser tidak hang pada berkas besar
│   ├── zerogpu-client.ts      # Klien Gradio @gradio/client untuk Hugging Face ZeroGPU Space
│   └── vercel-inference-client.ts # Klien opsional endpoint inferensi Vercel
├── api/
│   └── predict.py             # Serverless function Python opsional untuk inferensi di Vercel
├── spaces/zerogpu/            # Paket minimal untuk Hugging Face ZeroGPU Space (app.py, requirements.txt, README.md)
├── checkpoints/
│   └── indobert_rcnn_stunting.pt  # Checkpoint model terlatih (disimpan via Git LFS)
├── research/                  # Skrip reproduksi eksperimen skripsi (praproses, grid CURE, ablasi IndoBERT, GPU training)
├── tests/                     # Pengujian unit Python & kesetaraan port TypeScript
├── requirements.txt           # Dependensi Python backend & eksperimen
├── package.json               # Dependensi Node.js / Next.js frontend
├── Dockerfile                 # Kontainer Docker untuk deploy backend Flask (mis. Hugging Face Spaces)
└── DEPLOY.md                  # Panduan deploy (Lokal, HF Spaces Docker/ZeroGPU, Vercel) & privasi data
```

---

## 3. Prasyarat Sistem (PC Baru / Kosong)

Siapkan perangkat lunak berikut sebelum meng-clone repositori:
1. **Git** dan **Git LFS** (wajib agar file bobot model `checkpoints/indobert_rcnn_stunting.pt` berukuran ~510 MB terunduh penuh, bukan sekadar pointer teks).
2. **Python 3.11 atau lebih baru** (direkomendasikan Python 3.11–3.13) beserta `pip`.
3. **Node.js LTS** (v20+ / LTS terbaru) beserta `npm` untuk antarmuka Next.js.
4. *(Opsional, sangat disarankan untuk berkas besar)* **GPU NVIDIA + driver CUDA** agar inferensi IndoBERT-RCNN berjalan puluhan kali lebih cepat dibanding CPU.

---

## 4. Instalasi dari Nol (Clone, Model LFS, Backend & Frontend)

### A. Clone Repositori & Tarik Checkpoint Model (Git LFS)

```powershell
git lfs install
git clone https://github.com/reyprwr/Stunting.git
cd Stunting
git lfs pull
```

Pastikan berkas checkpoint default sudah terunduh utuh (sekitar **510 MB**, bukan ~130 byte pointer LFS):

```powershell
Get-Item .\checkpoints\indobert_rcnn_stunting.pt | Select-Object Name, Length
```

Karena berkas sudah bernama **`checkpoints\indobert_rcnn_stunting.pt`** (sesuai `DEFAULT_CHECKPOINT_PATH` di `app.py`), Anda **tidak perlu mengubah nama file maupun menyetel `INDOBERT_CHECKPOINT_PATH`** kecuali ingin memuat file checkpoint lain.

*(Opsional: jika Anda memulai dari folder kosong secara manual alih-alih `git clone`:)*
```powershell
mkdir Stunting
cd Stunting
git init
git lfs install
git remote add origin https://github.com/reyprwr/Stunting.git
git fetch origin
git checkout -b main origin/main
git lfs pull
```

### B. Instalasi Dependensi Backend Python (CPU atau GPU CUDA)

```powershell
pip install -r requirements.txt
```

> **Penting bagi pengguna GPU NVIDIA (Windows):**  
> `pip install -r requirements.txt` secara default mengunduh `torch` versi **CPU-only** dari PyPI sehingga inferensi untuk ~29 ribu baris akan lambat di CPU. Jika PC Anda memiliki GPU NVIDIA (`nvidia-smi` tersedia), ganti `torch` ke build **CUDA 12.8**:
>
> ```powershell
> pip uninstall -y torch
> pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
> ```
>
> Verifikasi bahwa PyTorch mendeteksi GPU (`True`):
> ```powershell
> python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-only')"
> ```

### C. Instalasi Dependensi Frontend Next.js

```powershell
npm install
```

*(Catatan PowerShell Windows: jika muncul error `running scripts is disabled on this system` saat menjalankan `npm`, gunakan `npm.cmd` sebagai pengganti `npm`, atau izinkan skrip lokal sekali saja dengan `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.)*

---

## 5. Cara Menjalankan Aplikasi Secara Lokal

Jalankan **dua terminal secara bersamaan** dari folder root repositori (`Stunting`):

### Terminal 1 — Backend Flask (`http://127.0.0.1:5000`)

```powershell
python app.py
```

Verifikasi backend & checkpoint dengan membuka `http://127.0.0.1:5000/api/health`. Pastikan respons menampilkan:
```json
{
  "has_trained_checkpoint": true,
  "checkpoint_path": "indobert_rcnn_stunting.pt",
  "status": "healthy"
}
```
*(Jika Anda menyimpan checkpoint dengan nama/lokasi berbeda, set variabel lingkungan sebelum menjalankan `python app.py`: `$env:INDOBERT_CHECKPOINT_PATH = "D:\path\ke\checkpoint.pt"`.)*

### Terminal 2 — Frontend Next.js (`http://localhost:3000`)

```powershell
$env:NEXT_PUBLIC_API_URL = "http://127.0.0.1:5000"
$env:NEXT_PUBLIC_VERCEL_INFERENCE = "false"
npm run dev
```
*(Gunakan `npm.cmd run dev` jika ExecutionPolicy PowerShell memblokir `npm.ps1`.)*

Buka **`http://localhost:3000`** di browser:
- Pastikan badge di atas bertuliskan hijau **`Model IndoBERT-RCNN (server)`**.
- Untuk uji cepat, klik **Gunakan Data Contoh** (~2–10 detik). Untuk berkas penuh (~29 ribu baris), gunakan backend dengan GPU/CUDA (sekitar beberapa menit; hindari mengklik analisis berulang kali selagi proses berjalan karena server membatasi 1 pekerjaan analisis aktif dalam satu waktu).

---

## 6. Tutorial Pemakaian Aplikasi (Antarmuka Web)

1. **Siapkan Berkas Excel (`.xlsx` / `.xls`)**:
   - Gunakan tombol **Unduh Format Contoh** di pojok kanan atas untuk melihat struktur kolom yang dikenali sistem, atau siapkan berkas e-PPGBM/Posyandu (mendukung banyak lembar kerja / *multi-sheet*).
   - Kolom wajib: `JK`, `Berat`, `Tinggi`, `ZS TB/U`, `ZS BB/U`, `ZS BB/TB`, serta `Usia` (dalam bulan) atau `Tgl Lahir`.
   - Demi privasi (UU No. 27 Tahun 2022), kolom identitas (`Nama`, `NIK`, `Alamat`, nama orang tua) otomatis dibuang sebelum diproses dan tidak ditampilkan.
2. **Unggah Berkas atau Pakai Data Sintetis**:
   - Seret-lepas (*drag and drop*) atau klik area unggah berkas Excel Anda, **atau** langsung tekan tombol **Gunakan Data Contoh** untuk mencoba alur analisis dengan data sintetis bawaan.
3. **Atur Parameter CURE & Tanggal Acuan *(Opsional)***:
   - Buka panel lipat **Pengaturan Parameter CURE & Tanggal Acuan**:
     - **Jumlah Klaster (`k`)**: rentang `1–20` (nilai baku kode `4`; konfigurasi terbaik hasil riset pada data e-PPGBM 2024–2025 adalah `k = 6`).
     - **Titik Perwakilan (`c`)**: rentang `1–20` (nilai baku `5`).
     - **Faktor Penyusutan (`α`)**: rentang `0–1` (nilai baku `0.30`; konfigurasi terbaik riset `0.50`).
     - **Tanggal Acuan Usia**: dipakai menghitung usia dari `Tgl Lahir` jika berkas tidak memiliki kolom `Usia` atau tanggal ukur.
     - **Ukuran Sampel CURE**: jumlah sampel acak untuk tahap hierarkis CURE (`2–5000`, default `1500`).
4. **Mulai Analisis**:
   - Klik **Mulai Analisis Berkas (<nama_file>)** dan tunggu hingga modal **Sedang Memproses Data** selesai. (Jika berkas sudah teranalisis, Anda juga dapat mengubah parameter `k`, `c`, `α` lalu klik **Terapkan & Kalkulasi Ulang Klaster**.)
5. **Tinjau Dasbor Hasil, Matriks & Tabel Balita**:
   - **Ringkasan & Kartu Profil Klaster**: menampilkan total anak lolos validasi, jumlah lembar, parameter CURE, distribusi anggota tiap klaster beserta label semantik konsensus IndoBERT-RCNN, serta daftar baris yang dikeluarkan (*Lihat Rincian*) jika ada data tidak lengkap/melanggar ambang WHO.
   - **Evaluasi Keselarasan & Interpretasi**: menampilkan tabulasi silang klaster CURE terhadap kategori Permenkes, nilai *Purity* & *Silhouette*, serta ringkasan **Interpretasi Temuan** otomatis.
   - **Pencarian, Penyaringan & Detail Saran**: gunakan tab lembar (bila *multi-sheet*), kolom **Cari balita...**, filter klaster (`Semua Klaster`), dan filter status gizi, lalu klik **Lihat Saran** pada baris anak untuk membuka jendela rincian asupan nutrisi, tindakan medis/sanitasi, dan jadwal pemantauan.
6. **Ekspor Hasil Excel**:
   - Klik **Unduh Excel Hasil** untuk mengunduh berkas `.xlsx` berisi ringkasan analisis, ID klaster, label semantik klaster, prediksi IndoBERT-RCNN beserta nilai keyakinan (*confidence*), rekomendasi gizi, serta lembar `Baris_Dikeluarkan` bila ada baris yang ditolak validasi.

---

## 7. Mode Operasi Lainnya & Deployment

Selain menjalankan backend Flask lokal, antarmuka Next.js mendukung beberapa mode (lihat rincian lengkap di [`DEPLOY.md`](DEPLOY.md)):

1. **Mode Tanpa Model (Browser-only)**: Jika `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_ZEROGPU_SPACE`, dan `NEXT_PUBLIC_VERCEL_INFERENCE` tidak diset, CURE berjalan penuh di browser (`lib/cure.ts`) dengan label aturan ambang Permenkes RI No. 2/2020 (bukan prediksi IndoBERT).
2. **Backend Flask di Hugging Face Spaces (Docker CPU)**: Cocok untuk deployment backend penuh tanpa kuota harian ZeroGPU; detail konfigurasi ada di [`DEPLOY.md`](DEPLOY.md).
3. **Hugging Face ZeroGPU Space (`spaces/zerogpu/`)**: Inferensi berbasis `@spaces.GPU` dengan checkpoint yang diunduh dari Kaggle melalui secret `KAGGLE_API_TOKEN`. Terikat batas kuota harian ZeroGPU gratis (~2 menit/hari tanpa login HF, ~5 menit/hari untuk akun gratis yang login).

---

## 8. Alur Pelatihan, Validasi, dan Pengujian Model

### A. Pencegahan *Data Leakage* & Pembagian Dataset
Fungsi `prepare_dataset_splits()` di `indobert_rcnn.py`:
- Memvalidasi keselarasan jumlah teks dan label serta menolak label di luar taksonomi 7 kelas.
- Mengelompokkan catatan yang identik ke partisi yang sama agar tidak terjadi *data leakage* antara *train*, *validation*, dan *test*.
- Melakukan pembagian terstratifikasi (`70%` latih, `15%` validasi, `15%` uji dengan `seed=42`).

### B. Pelatihan & Pemilihan Checkpoint Terbaik
Metode `IndoBERTRCNNPipeline.train()`:
- Membekukan 8 lapisan encoder pertama IndoBERT dan melatih lapisan 9–12 bersama BiLSTM (`256` per arah), Conv1D (`256` filter, kernel `3`), *attention-masked max-pooling*, dan kepala klasifikasi (`256 -> 128 -> 7`).
- Mengevaluasi *validation loss* pada tiap *epoch* dan menyimpan bobot terbaik berdasarkan *validation loss* terendah ke `checkpoints/indobert_rcnn_stunting.pt`.

### C. Menjalankan Pengujian Otomatis (`tests/`)

```powershell
python -m unittest discover tests/
```

---

## 9. Reproduksi Eksperimen Skripsi (`research/`)

> **Privasi Data (UU No. 27 Tahun 2022):** Data e-PPGBM BNBA bersifat pribadi. Jangan pernah meng-commit berkas `.xlsx` mentah, `research/out/`, maupun data anak ke repositori publik (`*.xlsx` dan `research/out/` sudah tercantum di `.gitignore`).

```powershell
python research/prepare_data.py "BY NAME BY ADDRESS 2023-2025.xlsx"
python research/exp_cure.py 14
python research/exp_cure_preprocessing.py
python research/exp_cure_detail.py
python research/exp_time.py
python research/exp_indobert.py 3
python research/exp_indobert.py 8 rcnn
python research/finalize_model.py
python research/exp_final.py 6 5 0.5
python research/blackbox.py
```

Untuk melatih ulang model final skripsi pada GPU NVIDIA (`8 epoch`, `batch_size=8`, `seed=42`) dengan lingkungan virtual `.venv-gpu` otomatis:

```powershell
py research/run_gpu_training.py
```

---

## 10. Transparansi & Batasan Metodologi Penelitian

1. **Integritas Checkpoint**: Inferensi neural membutuhkan berkas checkpoint `.pt` terlatih yang valid. Jika tidak tersedia, sistem memunculkan status belum dilatih (`ModelNotTrainedError` / badge tanpa model) tanpa memalsukan prediksi menggunakan aturan kata kunci.
2. **Pemisahan Evaluasi**: Evaluasi geometri klasterisasi (`Silhouette`, `DBI`, `CHI`) dipisahkan secara tegas dari evaluasi pelabelan semantik klaster (`Purity` & kesesuaian kelas mayoritas) serta evaluasi klasifikasi pada data uji terpisah (`Akurasi`, `F1 Makro`, `MCC`).
3. **Data Demonstrasi**: Data bawaan tombol *Gunakan Data Contoh* adalah data sintetis untuk pengujian perangkat lunak, bukan data klinis riil.
4. **Rekomendasi Intervensi**: Saran gizi yang ditampilkan merupakan panduan gizi masyarakat umum berdasarkan Permenkes RI No. 2 Tahun 2020 dan **tidak menggantikan diagnosis klinis** oleh tenaga kesehatan.
