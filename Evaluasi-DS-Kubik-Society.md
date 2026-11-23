# Evaluasi Pilot Model Rekomendasi pada Katalog Master DS (`kubik_society_catalog.csv`)

Capstone Asah 2026 · Tim **A26-CS077** · 23 November 2026 · Draf evaluasi pilot pada 121 produk olahan tim DS (**menunggu peninjauan label relevansi akhir bersama Shakyla**).

---

## 1. Analisis Keseimbangan Kelas & Kelengkapan Data (Side Quest)

Dari hasil pemeriksaan otomatis (`python recommender.py --catalog kubik_society_catalog.csv --inspect`):

- **Total produk:** `121` (`M0001`–`M0121`: 20 Shopee & TikTok, 11 Shopee, 90 TikTok).
- **Jumlah jenis produk setelah pemisahan kategori `Lainnya`:** `16` jenis produk.
- **Rasio ketidakseimbangan kelas (*imbalance ratio*):** **`46,0 : 1`** (`kemeja flanel`: 46 produk vs `buku`/`kemasan`/`knitwear`/`aksesoris`: 1 produk).
- **Kelengkapan deskripsi bersih (setelah pembuangan boilerplate toko):** hanya **`18 / 121` (14,9%)** terisi, sedangkan **`103 / 121` (85,1%)** kosong — memperkuat kebutuhan bisnis fitur Generator Draf Deskripsi Gemini pada dashboard admin.

| Kelompok | Jenis produk (`product_type`) | Jumlah produk | Kandidat sejenis | Perlakuan pada evaluasi |
| --- | --- | ---: | ---: | --- |
| **Memenuhi syarat (≥ 5 kandidat)** | `kemeja flanel` | 46 | 45 | Masuk rata-rata utama Precision@5 |
| | `t-shirt` | 27 | 26 | Masuk rata-rata utama Precision@5 |
| | `jaket` | 7 | 6 | Masuk rata-rata utama Precision@5 |
| | `kemeja stripe` | 7 | 6 | Masuk rata-rata utama Precision@5 |
| | `celana` | 7 | 6 | Masuk rata-rata utama Precision@5 |
| **Kategori kecil (< 5 kandidat)** | `gantungan kunci`, `topi`, `kemeja`, `parfum` | 4 | 3 | Dilaporkan terpisah |
| | `kacamata` | 3 | 2 | Dilaporkan terpisah |
| | `tas`, `hoodie` | 2 | 1 | Dilaporkan terpisah |
| | `kemasan`, `buku`, `knitwear`, `aksesoris` | 1 | 0 | Dilaporkan terpisah |

**Penanganan ketidakseimbangan kelas:**
1. Penyaringan kandidat berbasis `product_type` agar kelas mayoritas (`kemeja flanel` 46 produk, `t-shirt` 27 produk) tidak menenggelamkan kelas minoritas dan tidak muncul saran lintas jenis (misalnya parfum disarankan hoodie).
2. Evaluasi memisahkan kueri kategori kecil (`< 5` kandidat sejenis) dari rata-rata utama Precision@5 sesuai *Rencana Pengujian* Project Plan agar metrik tidak bias turun secara artifisial.

---

## 2. Dampak Praolah Boilerplate & Tuning Hyperparameter (10 Kueri Utama, Holdout)

Seluruh 14 kueri pada [relevance.ds.pilot.json](relevance.ds.pilot.json) (10 kueri utama across 5 kategori besar + 4 kueri kategori kecil) dikeluarkan dari proses `fit()` vectorizer (`holdout`) untuk mencegah kebocoran data (*data leakage*).

| Skenario / Konfigurasi | Parameter | Precision@5 (Utama, n=10) | Precision@3 (Top-3) | Catatan Dampak |
| --- | --- | ---: | ---: | --- |
| *Ablation: tanpa buang boilerplate toko* | `unigram` / `unigram-bigram` | `0,70` | — | Teks catatan retur/unboxing Shopee membuat `M0004` turun ke `0,20` dan `M0024` ke `0,40`. |
| **`unigram`** (baseline 1) | `ngram_range=(1,1)`, `sublinear_tf=False`, `name_weight=1` | `0,80` | `0,90` | Pembuangan boilerplate + praolah bilingual menaikkan P@5 sebesar **+0,10**. |
| **`unigram-bigram`** (baseline 2) | `ngram_range=(1,2)`, `sublinear_tf=False`, `name_weight=1` | **`0,82`** | `0,83` | Menangkap frasa 2 kata (mis. `longshirt stripe`), menaikkan `M0009` dari `0,40` → `0,60`. |
| **`unigram-tuned`** | `ngram_range=(1,1)`, `sublinear_tf=True`, `name_weight=2` | `0,80` | `0,90` | Stabil di P@5 `0,80` dan P@3 `0,90`. |
| **`unigram-bigram-tuned`** *(Terpilih sementara)* | `ngram_range=(1,2)`, `sublinear_tf=True`, `name_weight=2` | **`0,82`** | **`0,97`** | **P@5 tertinggi (`0,82`) sekaligus P@3 tertinggi (`0,9667`, 29/30 posisi teratas relevan!)**; merapikan urutan top-3 pada `M0009` (#1–#3) dan top-4 pada `M0004` (#1–#4). |

### Rincian per Kueri Utama (kandidat sejenis ≥ 5, n = 10)

| ID | Produk Uji | Jenis | `unigram` | `unigram-bigram` | `unigram-bigram-tuned` |
| --- | --- | --- | ---: | ---: | ---: |
| `M0001` | Flanel Jaket Combination Leather Wood | `jaket` | 0,60 | 0,60 | 0,60 |
| `M0009` | Longshirt Stripe Salur Pink | `kemeja stripe` | 0,40 | 0,60 | 0,60 *(top-3 100%)* |
| `M0048` | Zipper Shirt Stripe Wabash Pendek | `kemeja stripe` | 0,40 | 0,40 | 0,40 |
| `M0012` | Fleece Shortpants Halus | `celana` | 1,00 | 1,00 | 1,00 |
| `M0018` | Reguler Tshirt 20s Chaos Black | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0085` | Tshirt New Article 2024 Hand Eyes Star Black | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0092` | Tshirt New Article 2024 Skull Blue Benhur | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0004` | Flanel Veterano Worldwide Abstrak Black White | `kemeja flanel` | 0,80 | 0,80 | 0,80 *(top-4 100%)* |
| `M0024` | Flanel Veterano Shadow Plaid Tebal Halus | `kemeja flanel` | 1,00 | 1,00 | 1,00 |
| `M0040` | Flanel Veterano Dark Green Tebal Halus | `kemeja flanel` | 0,80 | 0,80 | 0,80 |
| **Rata-rata** | — | — | **0,80** | **0,82** | **0,82** |

### Laporan Terpisah Kueri Kategori Kecil (kandidat sejenis < 5, n = 4)

| ID | Produk Uji | Jenis | Kandidat | Relevan | Cocok (Semua Konfigurasi) |
| --- | --- | --- | ---: | ---: | ---: |
| `M0059` | Eau De Parfum 50ML Local | `parfum` | 3 | 3 | **3/3** |
| `M0016` | Kacamata Hitam Retro UV400 | `kacamata` | 2 | 2 | **2/2** |
| `M0102` | Hoodie Black Metal | `hoodie` | 1 | 1 | **1/1** |
| `M0008` | Buku Mulai Bisnis Dari Sekarang | `buku` | 0 | 0 | **0/0** |

---

## 3. Alasan Pemilihan Model Sementara & Tindak Lanjut

Konfigurasi **`unigram-bigram-tuned`** (`ngram_range=(1, 2)`, `sublinear_tf=True`, `name_weight=2`) dipilih sebagai default terbaru karena meraih **Precision@5 tertinggi (`0,82`)** sekaligus **kualitas urutan teratas terbaik (Precision@3 `0,97`)**, dan tetap seimbang pada produk TikTok yang tidak memiliki deskripsi maupun produk Shopee yang memiliki spesifikasi singkat.

**Langkah finalisasi:** Tinjau & sepakati draf label [relevance.ds.pilot.json](relevance.ds.pilot.json) bersama **Shakyla (DS)** serta perbarui CSV apabila revisi minor DS (2 *false match*, duplikat, dan pemecahan `Lainnya`) sudah dirilis.

```powershell
python -B recommender.py --catalog kubik_society_catalog.csv --inspect
python -B recommender.py --catalog kubik_society_catalog.csv --labels relevance.ds.pilot.json
```
