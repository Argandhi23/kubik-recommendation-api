# Layanan AI Rekomendasi Produk — Kubik Society

Capstone Asah 2026 · Tim **A26-CS077** · **Faqih Rafasha Argandhi** (`ae284b6y0563`, Next-Gen AI Engineer).

## Permasalahan & Tujuan

Kubik Society (UMKM fashion/clothing) membangun website mandiri untuk mengurangi ketergantungan pada marketplace yang memiliki potongan komisi tinggi (misalnya produk Rp290.000 menghasilkan sekitar Rp240.000 bersih). Pada sisi AI, terdapat dua fitur utama:

1. **Rekomendasi Produk Serupa (FastAPI + TF-IDF + Cosine Similarity):** membantu pengunjung pada halaman detail produk menemukan hingga 5 produk lain yang paling mirip secara otomatis tanpa memaksakan rekomendasi lintas jenis barang.
2. **Generator Draf Deskripsi Produk (Gemini API lewat backend):** membantu admin menyiapkan draf deskripsi produk secara cepat dan dapat disunting sebelum terbit (berdasarkan pemeriksaan awal katalog Shopee, 13 dari 31 produk belum memiliki deskripsi produk yang bersih dari teks boilerplate toko).

## Status Data & Sumber yang Digunakan

- **Kesepakatan tim:** format kolom, isi katalog final, dan standar `product_id` untuk integrasi website mengikuti dataset bersih resmi dari tim Data Science (**Shakyla & Juli**).
- **Data saat ini (prototipe kerja):**
  - `catalog.demo.csv` & `relevance.demo.json`: 8 produk sintetis (`DEMO-*`) untuk pengujian unit dan demo awal.
  - `catalog.shopee.csv` & `relevance.shopee.pilot.json`: katalog kerja lokal sementara berisi 31 produk dari 2 ekspor Shopee UMKM Kubik Society (ID masih kode Shopee sementara) untuk validasi alur awal sebelum CSV final DS tersedia.
- **Library utama:**
  - `fastapi` (`>=0.115,<1`) — framework REST API & dokumentasi OpenAPI/Swagger (`/docs`).
  - `uvicorn` (`>=0.34,<1`) — ASGI server.
  - `scikit-learn` (`>=1.6,<2`) — `TfidfVectorizer` dan `cosine_similarity`.
- **Deployment daring (prototipe aktif):**
  - Base URL: `https://kubik-recommendation-api.onrender.com`
  - OpenAPI / Swagger siap coba: `https://kubik-recommendation-api.onrender.com/docs`

## Jalankan & Uji Lokal (Windows PowerShell)

Masuk ke folder `ai-prototype`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest discover -v
.\.venv\Scripts\python.exe -B recommender.py --catalog catalog.shopee.csv --labels relevance.shopee.pilot.json
```

Menjalankan server lokal dengan katalog Shopee:

```powershell
$env:CATALOG_CSV = (Resolve-Path .\catalog.shopee.csv).Path
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Buka [OpenAPI lokal](http://127.0.0.1:8000/docs) untuk mencoba contoh request langsung melalui Swagger UI, atau jalankan verifikasi HTTP pada terminal kedua:

```powershell
.\.venv\Scripts\python.exe -B verify_http.py --base-url http://127.0.0.1:8000
```

Untuk mengganti katalog (misalnya saat CSV final dari DS siap), atur variabel lingkungan `CATALOG_CSV` ke path file CSV baru. Untuk mencoba konfigurasi bigram, atur `RECOMMENDER_CONFIG=unigram-bigram`, lalu mulai ulang server.

## Tahapan Preprocessing Data

Seluruh pemrosesan dilakukan di [recommender.py](recommender.py):

1. **Validasi & pembersihan struktur CSV (`load_catalog`)**: memeriksa kolom wajib (`product_id`, `name`, `category`), menolak baris kosong atau `product_id` duplikat, menyimpan ID sebagai string agar tidak terpotong, dan merapikan spasi berlebih.
2. **Penggabungan fitur teks**: menggabungkan kolom `name`, `category`, `description_clean`, `material`, `color`, dan `pattern`.
3. **Praolah teks (`preprocess_text`)**:
   - *Casefolding* ke huruf kecil.
   - Menghapus tanda baca dan simbol non-alfanumerik.
   - Normalisasi variasi ejaan/typo katalog (misalnya `vetrano` → `veterano`, `flannel` → `flanel`, `tshirt` → `kaos`, `hearthbreak` → `heartbreak`).
   - Menghapus stopword Bahasa Indonesia dan kata hubung umum (dengan fallback aman agar dokumen tidak pernah menjadi kosong).
4. **Penyaringan jenis produk (`product_type`)**: kandidat disaring hanya dari produk dengan `product_type` sama (fallback ke `category` jika `product_type` kosong), mengeluarkan produk sumber, dan hanya mengembalikan kandidat dengan kemiripan kosinus positif.

## Perbandingan Model & Evaluasi Awal

Model membandingkan dua konfigurasi pada representasi TF-IDF + cosine similarity:
- **`unigram`**: `ngram_range=(1, 1)`
- **`unigram-bigram`**: `ngram_range=(1, 2)`

Untuk mencegah kebocoran data (*data leakage*), seluruh produk yang menjadi kueri uji dikeluarkan (`holdout`) saat proses `fit()` vectorizer. Sesuai Project Plan, **Precision@5** menggunakan penyebut tetap 5 pada kueri uji yang memiliki **minimal 5 kandidat sejenis**, sedangkan kueri dengan kandidat sejenis kurang dari 5 dilaporkan secara terpisah.

### Hasil Pilot pada Katalog Kerja Shopee (31 produk, 7 kueri pilot)

- **Rata-rata Utama Precision@5 (kandidat sejenis ≥ 5, n = 2 kueri: Kaos & Kemeja Flanel):**

| Konfigurasi | Kaos Chaos Black 20s | Kemeja Flanel Shadow Plaid | Rata-rata Precision@5 |
| --- | ---: | ---: | ---: |
| `unigram` (`(1, 1)`) | 0,80 (4/5) | 1,00 (5/5) | **0,90** |
| `unigram-bigram` (`(1, 2)`) | 0,80 (4/5) | 1,00 (5/5) | **0,90** |

- **Laporan Terpisah Kueri Kandidat Sejenis < 5 (n = 5 kueri):** seluruh kecocokan relevan yang tersedia berhasil ditemukan oleh kedua konfigurasi (`Kemeja Stripe`: 1/1, `Jaket`: 0/0, `Carabiner`: 1/1, `Kacamata`: 2/2, `Topi`: 1/1).

**Alasan pemilihan sementara:** `unigram` dipilih sebagai konfigurasi default sementara karena memperoleh performa setara `unigram-bigram` dengan dimensi fitur lebih ringkas dan inferensi lebih cepat. Rincian lengkap ada di [Evaluasi-Awal-Kubik-Society.md](Evaluasi-Awal-Kubik-Society.md). **Evaluasi akhir** akan dijalankan ulang setelah katalog final DS dan label relevansi resmi bersama Shakyla selesai disusun.

## Kontrak Data Katalog (Menunggu Final DS)

| Kolom | Aturan |
| --- | --- |
| `product_id` | Wajib, unik, string (mengikuti standar ID final dari tim DS & database Laravel). |
| `name`, `category` | Wajib. |
| `product_type` | Sangat disarankan (dipakai menyaring produk sejenis; jika kosong otomatis memakai `category`). |
| `description_clean`, `material`, `color`, `pattern` | Opsional. Bersihkan teks promo/retur/unboxing toko; kosongkan jika atribut belum tersedia. |

## Kontrak REST API (untuk Integrasi Laravel)

| Permintaan | Hasil |
| --- | --- |
| `GET /health` | `200` dengan `{"status":"ok"}` setelah katalog dimuat. |
| `GET /v1/recommendations/{product_id}?limit=5` | `200` dengan `{"product_id": "...", "recommendations": ["id1", ...]}` berurutan dari kemiripan tertinggi (`limit` opsional, default `5`, rentang `1–5`). |
| Produk dikenal, belum ada alternatif sejenis | `200` dengan `{"product_id": "...", "recommendations": []}`. |
| ID belum ada di katalog model | `404` dengan `{"detail":"PRODUCT_NOT_FOUND"}`. |
| `limit` di luar rentang atau bukan integer | `422` dengan detail validasi FastAPI. |

Catatan integrasi Laravel (Tafrih & Adit):
- Ambil detail produk (nama, harga, stok, foto) dari MySQL mengikuti urutan `recommendations`.
- Sembunyikan bagian **Produk Serupa** saat hasil `[]`.
- Gunakan fallback rekomendasi produk sejenis dari MySQL saat API timeout, error, atau `404`, serta pertimbangkan caching untuk mengantisipasi *cold start* free tier Render.

## Halaman Uji Offline

Buka `Uji-Rekomendasi-Kubik-Society.html` langsung di browser untuk memeriksa rekomendasi seluruh 31 produk Shopee secara offline. Jika katalog atau model berubah, perbarui file HTML dengan:

```powershell
.\.venv\Scripts\python.exe -B build_preview.py
```

## Rancangan Generator Deskripsi Gemini (Main Quest ke-2)

Input atribut yang diusulkan: `name`, `category`, `material`, `color`, `pattern`, dan catatan produk faktual.

> Tulis draf deskripsi produk fashion dalam bahasa Indonesia, maksimal dua paragraf pendek. Gunakan hanya atribut yang diberikan. Abaikan atribut kosong. Hindari klaim promo, stok, ukuran, garansi, dan bahan yang belum dikonfirmasi. Keluarkan isi deskripsi saja.

Alur yang disiapkan untuk integrasi bersama Tafrih: dipanggil lewat backend saat admin memilih **Buat draf**, ditampilkan di kolom teks yang bisa disunting admin sebelum publikasi, disertai penyimpanan riwayat draf dan fallback pengisian manual jika API gagal atau kuota habis.

## Referensi

- [FastAPI Lifespan Events](https://fastapi.tiangolo.com/advanced/events/)
- [scikit-learn TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn cosine_similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)
