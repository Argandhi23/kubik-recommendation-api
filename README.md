# Layanan AI Rekomendasi Produk — Kubik Society

Capstone Asah 2026 · Tim **A26-CS077** · **Faqih Rafasha Argandhi** (`ae284b6y0563`, Next-Gen AI Engineer).

## Permasalahan & Tujuan

Kubik Society (UMKM fashion/clothing) membangun website mandiri untuk mengurangi ketergantungan pada marketplace yang memiliki potongan komisi tinggi (misalnya produk Rp290.000 menghasilkan sekitar Rp240.000 bersih). Layanan AI ini menyelesaikan dua masalah utama:

1. **Rekomendasi Produk Serupa (FastAPI + TF-IDF + Cosine Similarity):** membantu pengunjung di halaman detail produk menemukan hingga 5 produk sejenis yang paling relevan secara otomatis tanpa memaksakan rekomendasi lintas jenis barang.
2. **Generator Draf Deskripsi Produk (Gemini API lewat backend):** membantu admin membuat draf deskripsi produk secara cepat dan dapat disunting sebelum terbit. Berdasarkan audit katalog terbaru (`218` produk), **200 dari 218 produk (91,7%) belum memiliki deskripsi asli bebas boilerplate** dari ekspor Shopee `basic_info`.

## Sumber Data, API, dan Library

- **Dataset Master Katalog DS (utama, `v0.4.2`):** `kubik_society_catalog.csv` (`218` produk unik, ID stabil `M0001`–`M0223` tanpa 5 listing duplikat pensiun `M0104, M0109, M0148, M0172, M0213`, `26` kategori, `0` `Lainnya`, `44` kolom termasuk `variation_option_1..7`, `material`, `color`, `pattern`, `price`, `price_source`, `stock`, `stock_source`) hasil penggabungan sinkronisasi toko Shopee live (`186` berfoto dengan harga live `shopee_live`, termasuk 8 produk baru `M0216`–`M0223`), `basic_info` Shopee (`31` deskripsi awal), dan ekspor TikTok Shop (`107` aktif + `3` alias = `110`; `75` pasangan lintas platform, `111` Shopee saja, `32` TikTok historis).
- **Dataset Pendukung / Pengujian:**
  - `catalog.demo.csv` & `relevance.demo.json`: 8 produk sintetis (`DEMO-*`) untuk uji unit.
  - `relevance.ds.pilot.json`: draf label relevansi pilot (16 kueri: 12 kueri utama + 4 kueri kategori kecil) untuk evaluasi model.
- **Library & API Utama:**
  - `fastapi` (`>=0.115,<1`) — REST API & dokumentasi OpenAPI/Swagger (`/docs`).
  - `uvicorn` (`>=0.34,<1`) — ASGI server.
  - `scikit-learn` (`>=1.6,<2`) — `TfidfVectorizer` dan `cosine_similarity`.
  - **Google Gemini REST API (`generativelanguage.googleapis.com/v1beta`)** — model utama `gemini-flash-lite-latest` dengan cadangan otomatis `gemini-3.5-flash-lite`, dipanggil dari backend Laravel (`kubik-society/app/Services/GeminiDescriptionService.php`) menggunakan kunci server `KUBIK_GEMINI_API_KEY`/`GEMINI_API_KEY`.
- **Deployment Daring:**
  - Base URL: https://kubik-recommendation-api.onrender.com
  - OpenAPI / Swagger siap coba: https://kubik-recommendation-api.onrender.com/docs

## Jalankan & Uji Lokal (Windows PowerShell)

Masuk ke folder `ai-prototype`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -v
.\.venv\Scripts\python.exe -B recommender.py --catalog kubik_society_catalog.csv --inspect
.\.venv\Scripts\python.exe -B recommender.py --catalog kubik_society_catalog.csv --labels relevance.ds.pilot.json
```

Menjalankan server lokal (default otomatis memakai `kubik_society_catalog.csv` dan konfigurasi `unigram-bigram-tuned`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Buka [OpenAPI lokal](http://127.0.0.1:8000/docs) atau jalankan uji kontrak HTTP pada terminal kedua:

```powershell
.\.venv\Scripts\python.exe -B verify_http.py --base-url http://127.0.0.1:8000
```

Untuk mengganti katalog atau konfigurasi model, atur environment variable `CATALOG_CSV` dan `RECOMMENDER_CONFIG` (`unigram`, `unigram-bigram`, `unigram-tuned`, atau `unigram-bigram-tuned`), lalu mulai ulang server.

## Tahapan Preprocessing & Penanganan Ketidakseimbangan Kelas

Seluruh pemrosesan diterapkan di [recommender.py](recommender.py):

1. **Adaptasi & validasi skema CSV (`load_catalog`)**: otomatis mendukung format DS (`product_id_internal`, `product_name_raw`, `category`, `description`, `variation_option_*`) maupun format sederhana (`product_id`, `name`, `category`), menolak duplikasi ID, dan menyimpan ID sebagai string.
2. **Pembuangan boilerplate toko (`strip_boilerplate`)**: menghapus teks berulang marketplace yang merusak bobot TF-IDF (*Welcome to Clothing Company*, blok *Catatan retur/garansi/video unboxing*, *SIZE EURO*, *Free stiker*, *Happy shoping*, dll.) sambil mempertahankan spesifikasi produk faktual (bahan, kancing/zipper, dimensi, UV400).
3. **Pemisahan kategori campuran (`refine_product_type`)**: memecah kategori `Lainnya` dari CSV awal menjadi jenis produk spesifik (`parfum`, `hoodie`, `topi`, `tas`, `knitwear`, `aksesoris`, `t-shirt`) agar parfum tidak direkomendasikan hoodie/tas.
4. **Praolah teks bilingual (`preprocess_text`)**: *casefolding*, penghapusan nama brand berulang & tanda baca, normalisasi typo/sinonim Indonesia–Inggris (`vetrano`→`veterano`, `worlwide`→`worldwide`, `leoparf`→`leopard`, `coffe`→`coffee`, `mocca`→`mocha`, `coklat`→`cokelat`, `brawjiaya`→`brawijaya`, `tshirt`→`kaos`, `salur`/`strip`/`garis`→`stripe`, `black`→`hitam`, `green`→`hijau`, `white`→`putih`, dll.), serta penghapusan stopword dengan fallback aman.
5. **Penanganan ketidakseimbangan kelas (`67:1`)**: katalog terbaru (`218` produk) didominasi `kemeja flanel` (67) dan `t-shirt` (49), sedangkan kelas kecil seperti `gantungan kunci` (5), `kacamata`/`parfum` (4), `hoodie`/`asbak` (2), dan 13 kategori unik (1 produk) memiliki kandidat terbatas. Model menyaring kandidat hanya dalam `product_type` yang sama agar kelas mayoritas tidak mendominasi, dan evaluasi memisahkan kategori dengan `< 5` kandidat dari rata-rata utama Precision@5.

## Perbandingan Model, Tuning, & Alasan Pemilihan

Evaluasi menggunakan `holdout` (seluruh 16 kueri uji dikeluarkan saat `fit()` TF-IDF sehingga latih pada `202` produk untuk mencegah *data leakage*) dengan metrik utama **Precision@5** (penyebut tetap 5 pada kueri dengan ≥ 5 kandidat sejenis) dan metrik urutan teratas **Precision@3**. Rincian lengkap ada di [Evaluasi-DS-Kubik-Society.md](Evaluasi-DS-Kubik-Society.md).

### Hasil Evaluasi pada Katalog Terbaru (`218` produk, 12 kueri utama across 7 kategori besar + 4 kueri kategori kecil terpisah)

| Konfigurasi | Detail Parameter | Precision@5 (Utama, n=12) | Precision@3 (Top-3) |
| --- | --- | ---: | ---: |
| `unigram` | `(1, 1)`, `sublinear_tf=False`, `name_weight=1` | `0,9167` | `0,9444` |
| `unigram-bigram` | `(1, 2)`, `sublinear_tf=False`, `name_weight=1` | `0,9167` | `0,9722` |
| `unigram-tuned` | `(1, 1)`, `sublinear_tf=True`, `name_weight=2` | `0,9167` | `1,0000` |
| **`unigram-bigram-tuned`** *(Terpilih)* | **`(1, 2)`, `sublinear_tf=True`, `name_weight=2`** | **`0,9333`** | **`1,0000`** |

- **Laporan terpisah 4 kueri kategori kecil (`< 5` kandidat):** `M0060` Parfum (`3/3`), `M0016` Kacamata (`3/3`), `M0101` Hoodie (`1/1`), `M0008` Buku (`0/0`) — seluruh konfigurasi meraih kecocokan penuh sesuai kandidat tersedia.
- **Alasan pemilihan `unigram-bigram-tuned`:**
  1. Meraih **Precision@5 tertinggi tunggal (`0,9333`)** sekaligus **Precision@3 sempurna `1,0000`** (36/36 posisi Top-3 relevan) berkat atribut faktual (`material`, `color`, `pattern`), normalisasi frasa/majemuk (`t-shirt`→`kaos`, `grow up`→`growup`, `redblack`→`merah hitam`), penghapusan 5 duplikat tanpa menggeser ID, dan 0 kategori `Lainnya`.
  2. Bigram + `sublinear_tf=True` + `name_weight=2` lebih presisi membedakan sub-jenis produk (`Wabash Zipper` `M0049` `1,00` vs `0,80` pada `unigram-tuned`, `M0004` `1,00` vs `0,80` pada `unigram-tuned`, serta `M0024` `1,00` vs `0,80` pada `unigram`).

## Artefak Model AI (Google Drive)

Model TF-IDF `unigram-bigram-tuned` (`kubik_tfidf_recommender_v0.4.2.pkl`, `218` produk) juga diekspor terpisah dari berkas ZIP kode sumber (sesuai panduan Asah 2026) ke Google Drive tim dengan izin akses unduh bagi `capstone@student.devacademy.id` (tautan Google Drive dicantumkan pada Dokumen Project Brief & README utama tim). Selain mengunduh artefak `.pkl`, model dapat langsung dilatih ulang secara deterministik dari `kubik_society_catalog.csv` dalam < 1 detik saat layanan `uvicorn main:app` dijalankan.

## Kontrak REST API (untuk Integrasi Laravel)

| Permintaan | Hasil |
| --- | --- |
| `GET /health` | `200` dengan `{"status":"ok"}` setelah katalog dimuat. |
| `GET /v1/recommendations/{product_id}?limit=5` | `200` dengan `{"product_id": "...", "recommendations": ["M0011", ...]}` berurutan dari kemiripan tertinggi (`limit` opsional, default `5`, rentang `1–5`). |
| Produk dikenal, belum ada alternatif sejenis | `200` dengan `{"product_id": "M0008", "recommendations": []}`. |
| ID belum ada di katalog model | `404` dengan `{"detail":"PRODUCT_NOT_FOUND"}`. |
| `limit` di luar rentang atau bukan integer | `422` dengan detail validasi FastAPI. |

Catatan integrasi Laravel & Frontend (kontrak tertulis final di `../kubik-society/docs/API_CONTRACT.md`):
- Gunakan kolom **`product_code`** pada tabel `products` Laravel untuk menyimpan **`product_id_internal` (`M0001`–`M0223`)** sebagai kunci sinkronisasi ke FastAPI.
- Endpoint proxy Laravel: **`GET /api/v1/products/{product}/recommendations?limit=5`** (menerima `id`, `product_code`, atau `slug`) dengan timeout singkat (`4` detik), cache daftar ID rekomendasi, *hydrate* detail produk aktif dari database sesuai urutan FastAPI, serta fallback kategori sejenis saat FastAPI *cold-start*/timeout/error/`404`.
- Frontend (`ProductDetail.tsx`) memanggil endpoint proxy Laravel tersebut dan **menyembunyikan section Produk Serupa** saat hasil akhir `[]` (mis. `M0008` Buku).

## Halaman Uji Offline

Buka `Uji-Rekomendasi-Kubik-Society.html` langsung di browser untuk meninjau rekomendasi seluruh 218 produk katalog terbaru secara offline. Bangun ulang setelah perubahan dengan:

```powershell
.\.venv\Scripts\python.exe -B build_preview.py
```

## Generator Draf Deskripsi Gemini (Main Quest ke-2 & Side Quest Prompt/Error Handling)

Diimplementasikan di backend Laravel (`../kubik-society/app/Services/GeminiDescriptionService.php` & `AdminAiDescriptionController.php`) dan terintegrasi pada form produk di dashboard admin React (`../kubik-society-frontend/src/pages/Admin.tsx`).

- **Endpoint Admin (khusus `auth:sanctum` + `admin`):**
  - `POST /api/v1/admin/ai/generate-description` — menghasilkan draf deskripsi editable dan otomatis menyimpannya ke tabel `ai_description_drafts`.
  - `GET /api/v1/admin/ai/description-drafts` — mengambil riwayat draf AI admin.
- **Prompt Terstruktur + 3 Few-Shot (`kubik-v1-fewshot`):**
  - `systemInstruction` menetapkan gaya bahasa Kubik Society (streetwear lokal, kasual-modern, bahasa Indonesia, maksimal 2 paragraf pendek ~55–105 kata, teks murni tanpa markdown), hanya memakai atribut faktual input (`name`, `category`, `collection`, `fabric`, `fit`, `color`, `pattern`, `key_features`, `notes`), mengabaikan atribut kosong, dan melarang halusinasi harga/promo/stok/size chart/garansi/bahan.
  - Disertai **3 pasangan contoh *few-shot*** (Kemeja Flanel, T-Shirt dengan atribut parsial, dan Kacamata UV400 tanpa `fabric`/`fit`) agar gaya penulisan konsisten lintas kategori.
- **Contoh Output Nyata (`gemini-flash-lite-latest`, `1153 ms`):**
  - Input `M0024` (`Kemeja Flanel Veterano Shadow Plaid`, `Cotton Flanel`, `Boxy Fit`, `Hitam`, `Shadow Plaid`, `Kancing depan`, `Main Label Woven`):
    > Kemeja Flanel Veterano Shadow Plaid hadir dengan motif shadow plaid bernuansa hitam yang mudah dipadukan untuk gaya kasual harian. Dibuat dari bahan cotton flanel berkualitas dengan potongan boxy fit, kemeja ini menawarkan tampilan santai yang tetap nyaman untuk berbagai aktivitas.
    >
    > Dilengkapi fitur kancing depan serta detail main label woven khas Kubik Society, pakaian ini sangat cocok dipakai sebagai atasan langsung maupun outer untuk melengkapi gaya streetwear andalanmu.
  - Input `M0085` (produk TikTok tanpa deskripsi, hanya `name`, `category: T-Shirt`, `color: Hitam`): model tidak mengarang bahan maupun potongan (`fabric`/`fit` tetap diabaikan).
- **Penanganan Input Invalid, Timeout, Kuota Gratis, & Fallback Manual:**
  - Input tidak valid (`name` kosong) → `422 VALIDATION_ERROR`.
  - Non-admin / belum login → `401`/`403`.
  - Model utama sibuk (`503`) → otomatis coba ulang sekali ke model cadangan (`gemini-3.5-flash-lite`).
  - Batas kuota gratis (`429 GEMINI_QUOTA_EXCEEDED`), lambat/timeout (`504 GEMINI_TIMEOUT`), atau kunci belum aktif (`503 GEMINI_NOT_CONFIGURED`) → mengembalikan pesan jelas bahasa Indonesia + `manual_fallback_allowed: true` sehingga admin tetap dapat mengetik & menyimpan deskripsi secara manual.

## Referensi

- [Google Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
- [FastAPI Lifespan Events](https://fastapi.tiangolo.com/advanced/events/)
- [scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)
