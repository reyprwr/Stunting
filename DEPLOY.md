# Menjalankan & Deploy

Aplikasi punya dua bagian:

- **Backend Flask** (`app.py`, port 5000) menjalankan CURE (`cure.py`) dan IndoBERT-RCNN dari checkpoint `checkpoints/indobert_rcnn_stunting.pt`. Endpoint untuk front end: `POST /api/analyze`.
- **Front end Next.js** (`app/`, `lib/`). Bila `NEXT_PUBLIC_API_URL` diset, berkas dikirim ke backend. Tanpa itu, CURE berjalan di browser. IndoBERT dapat diaktifkan secara opt-in melalui Hugging Face ZeroGPU (`NEXT_PUBLIC_ZEROGPU_SPACE`) atau Vercel (`NEXT_PUBLIC_VERCEL_INFERENCE=true`); tanpa persetujuan tersebut, label yang dipakai tetap **Kategori Permenkes (aturan ambang)**. Mode aktif selalu ditampilkan sebagai badge.

## 1. Lokal

```bash
# Backend (Python 3.11+; torch CPU sudah cukup)
pip install -r requirements.txt
python app.py                                   # http://localhost:5000  (cek: /api/health)

# Front end, di terminal lain
npm install
NEXT_PUBLIC_API_URL=http://localhost:5000 npm run dev      # http://localhost:3000
# PowerShell: $env:NEXT_PUBLIC_API_URL="http://localhost:5000"; npm run dev
```

Tanpa konfigurasi backend, `npm run dev` berjalan dalam mode browser tanpa model.
Tes: `python -m unittest discover tests/` (tes port CURE TypeScript butuh Node ≥ 22.6).

Parameter `POST /api/analyze` (multipart): `file` (.xlsx/.xls), `n_clusters`, `n_representatives`, `shrink_factor`, `sample_size`, `reference_date` (YYYY-MM-DD). `reference_date` adalah tanggal ukur yang dipakai untuk menghitung usia bila berkas hanya punya `Tgl Lahir`.

## 2. Backend di Hugging Face Spaces (Docker, CPU)

1. Buat Space baru: **SDK = Docker**, hardware **CPU basic**.
2. Isi repo Space dengan: `Dockerfile`, `requirements.txt`, semua `*.py` (`app.py`, `cure.py`, `indobert_rcnn.py`, `pipeline.py`, `evaluation.py`), folder `templates/`, dan `checkpoints/indobert_rcnn_stunting.pt`.
   Checkpoint (~500 MB) wajib diunggah lewat Git LFS (`git lfs track "*.pt"`) atau `huggingface-cli upload <user>/<space> checkpoints/indobert_rcnn_stunting.pt checkpoints/indobert_rcnn_stunting.pt`.
   **Jangan** ikut mengunggah berkas data (`*.xlsx`).
3. Tambahkan front matter ini di bagian atas `README.md` Space:
   ```yaml
   ---
   title: CURE IndoBERT Stunting API
   sdk: docker
   app_port: 7860
   ---
   ```
4. Di *Settings → Variables*, set `ALLOWED_ORIGINS=https://cure-indobert.vercel.app` (bisa lebih dari satu, dipisah koma).
5. Setelah build selesai, cek `https://<user>-<space>.hf.space/api/health`. Hasilnya harus `"has_trained_checkpoint": true`.

Catatan: CURE hierarkis di Python lambat untuk `sample_size` besar. Gunicorn diberi timeout 30 menit, tetapi gunakan sampel kecil (mis. 300–800) di CPU basic.

## 3. Front end di Vercel

*Project → Settings → Environment Variables*: tambahkan `NEXT_PUBLIC_API_URL=https://<user>-<space>.hf.space` (tanpa `/` di akhir), lalu **Redeploy**. Variabel ini ditanam saat build, jadi perubahan baru berlaku setelah redeploy.

## 4. IndoBERT gratis via Hugging Face ZeroGPU

Mode ini menjalankan CURE di browser dan hanya mengirim teks catatan klinis ke Space publik setelah pengguna mencentang persetujuan. Pilih jalur ini bila tidak memakai backend Flask di atas.

1. Buat Hugging Face Space dengan SDK **Gradio**, lalu pilih hardware **ZeroGPU** pada pengaturan Space. Akun pemilik perlu memenuhi persyaratan ZeroGPU Hugging Face.
2. Salin isi `spaces/zerogpu/` ke akar repositori Space dan salin `indobert_rcnn.py` dari akar proyek ke akar Space. Jangan unggah checkpoint, workbook, atau token Kaggle ke repositori.
3. Pada *Settings → Variables and secrets*, tambahkan secret `KAGGLE_API_TOKEN`. Buat token API dari pengaturan Kaggle akun yang memiliki akses ke model privat `reyvoprawira/indobert-rcnn-stunting/pytorch/e50-warmstart`. Space mengunduh checkpoint versi 1 saat mulai.
4. Tunggu Space selesai membangun dan memuat checkpoint. Endpoint Gradio bernama `/predict` menerima array JSON berisi hingga 32 catatan per batch.
5. Di Vercel, hapus `NEXT_PUBLIC_API_URL` bila ada, lalu tambahkan `NEXT_PUBLIC_ZEROGPU_SPACE=<owner>/<space-name>` (atau URL `https://<space>.hf.space`) dan **Redeploy**. Nilai ini publik dan hanya menunjuk Space; token Kaggle harus tetap menjadi secret di Hugging Face.
6. Di situs, pengguna membiarkan kotak persetujuan tidak dicentang untuk CURE saja, atau mencentangnya untuk meminta prediksi IndoBERT.

ZeroGPU gratis memiliki kuota harian dan antrean; batas yang dipublikasikan dapat berubah (umumnya 5 menit/hari untuk akun Hugging Face gratis yang masuk dan 2 menit/hari tanpa masuk). Ini demo terbatas, bukan layanan tanpa batas atau SLA. Satu workbook besar mungkin menghabiskan kuota atau tertunda.

## 5. Privasi data (UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi)

- Data anak termasuk **data pribadi yang bersifat spesifik**. Unggah hanya data yang sudah **dianonimkan**: hapus Nama, NIK, alamat, dan nama orang tua. Kolom-kolom itu juga dibuang otomatis oleh API dan UI, tetapi jangan mengandalkannya.
- Pada mode ZeroGPU, workbook dan kolom non-catatan tetap diproses di browser; hanya isi kolom catatan klinis yang dikirim ke Space publik setelah persetujuan. Teks catatan tetap dapat berisi identitas, jadi anonimisasi terlebih dahulu. Space publik dapat dipanggil orang lain dan layanan gratis dapat berubah; jangan kirim data sensitif atau belum dianonimkan.
- Backend Flask tidak menyimpan berkas unggahan. Salinan sementara dihapus setelah diproses, dan log tidak memuat nama.
- Jangan menyimpan data balita di repositori GitHub atau Space. Bila pernah ter-*commit*, hapus dari riwayat git dan jadikan repositori privat.
- Rekomendasi gizi di aplikasi adalah panduan umum berbasis Permenkes No. 2/2020, bukan diagnosis medis.

## 6. IndoBERT on Vercel Hobby (best-effort, CPU only)

The Vercel Python function at `api/predict.py` accepts up to 32 clinical notes per request. CURE and the workbook stay in the browser; note text is sent only after the user checks the consent box. The function loads `checkpoints/indobert_rcnn_stunting_e50_warmstart.pt` from Git LFS and downloads the public IndoBERT tokenizer/config on cold start.

The checkpoint alone is about 510 MB, and PyTorch/Transformers make the function larger than Vercel's standard 500 MB Python bundle limit. For a Hobby-only attempt:

1. Keep the Vercel project on Hobby; do not enable paid features or upgrade.
2. For a first test, set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` and `NEXT_PUBLIC_VERCEL_INFERENCE=true` in the **Preview** environment variables, then deploy a preview. Leave Production unset until the preview is verified. Large Functions require Fluid Compute. On Hobby, included CPU, memory, and invocation allowances apply, and the deployment may pause if an allowance is exhausted; on paid plans, compute may be billed. If the project is not on Hobby, stop rather than upgrade or enable paid usage.
3. Keep `NEXT_PUBLIC_API_URL` unset so the workbook is not sent to another backend. The Vercel Git integration must check out the actual LFS object, not just its pointer; if it does not, the prediction endpoint returns HTTP 503.
4. Open the site and explicitly opt in before sending any notes. The function does not log note text. Anonymize clinical notes first; the Vercel endpoint is public and CPU-only, so cold starts and predictions may be slow. This is a feasibility test, not a production health service.
