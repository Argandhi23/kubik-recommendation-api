# Evaluasi Model Rekomendasi pada Katalog Master DS Terbaru (`kubik_society_catalog.csv`)

Capstone Asah 2026 · Tim **A26-CS077** · 28 November 2026 · Evaluasi pada **215 produk unik** katalog master terbaru (`M0001`–`M0215`: **181 produk aktif Shopee berfoto** dari ekspor `media_info` terbaru owner + **34 produk historis TikTok**, `26` kategori spesifik, `0` kategori `Lainnya`, `0` *false match*).

---

## 1. Analisis Keseimbangan Kelas & Kelengkapan Data (Side Quest)

Dari hasil pemeriksaan otomatis (`python recommender.py --catalog kubik_society_catalog.csv --inspect`):

- **Total produk:** `215` (`M0001`–`M0215`: `75` Shopee & TikTok, `106` Shopee saja, `34` TikTok saja).
- **Jumlah jenis produk (`product_type`):** `26` jenis produk (terstandarisasi penuh, `0` kategori `Lainnya`).
- **Rasio ketidakseimbangan kelas (*imbalance ratio*):** **`62,0 : 1`** (`kemeja flanel`: 62 produk vs 13 kategori spesifik berisi 1 produk).
- **Kelengkapan atribut & deskripsi bersih:**
  - `description_clean` (dari `basic_info` setelah pembuangan boilerplate toko): **`18 / 215` (8,4%)** terisi, **`197 / 215` (91,6%)** kosong — memperkuat kebutuhan bisnis fitur Generator Draf Deskripsi Gemini di admin.
  - Atribut faktual terekstrak (tanpa fabrikasi): `color` **`172 / 215` (80,0%)**, `variation_options` **`151 / 215` (70,2%)**, `pattern` **`112 / 215` (52,1%)**, `material` **`107 / 215` (49,8%)**.

| Kelompok | Jenis produk (`product_type`) | Jumlah produk | Kandidat sejenis | Perlakuan pada evaluasi |
| --- | --- | ---: | ---: | --- |
| **Memenuhi syarat (≥ 5 kandidat)** | `kemeja flanel` | 62 | 61 | Masuk rata-rata utama Precision@5 |
| | `t-shirt` | 49 | 48 | Masuk rata-rata utama Precision@5 |
| | `celana` | 20 | 19 | Masuk rata-rata utama Precision@5 |
| | `kemeja stripe` | 18 | 17 | Masuk rata-rata utama Precision@5 |
| | `jaket` | 14 | 13 | Masuk rata-rata utama Precision@5 |
| | `tas` | 8 | 7 | Masuk rata-rata utama Precision@5 |
| | `topi`, `kemeja` | 6 | 5 | Masuk rata-rata utama Precision@5 |
| **Kategori kecil (< 5 kandidat)** | `gantungan kunci`, `kacamata`, `parfum` | 5 | 4 | Dilaporkan terpisah |
| | `hoodie`, `asbak` | 2 | 1 | Dilaporkan terpisah |
| | `kemasan`, `buku`, `polo shirt`, `cardigan knitwear`, `pin`, `fullset`, `gamis`, `bandana`, `jam tangan`, `ikat pinggang`, `lanyard`, `korek api`, `stiker` | 1 | 0 | Dilaporkan terpisah |

**Penanganan ketidakseimbangan kelas:**
1. Penyaringan kandidat berbasis `product_type` agar kelas mayoritas (`kemeja flanel` 62, `t-shirt` 49) tidak mendominasi kelas kecil dan mencegah rekomendasi lintas jenis.
2. Evaluasi memisahkan kueri kategori kecil (`< 5` kandidat sejenis) dari rata-rata utama Precision@5 sesuai *Rencana Pengujian* Project Plan agar metrik tidak bias turun secara artifisial.

---

## 2. Perbandingan Model & Tuning Hyperparameter (12 Kueri Utama, Holdout)

Seluruh 16 kueri pada [relevance.ds.pilot.json](relevance.ds.pilot.json) (12 kueri utama across 7 kategori besar + 4 kueri kategori kecil) dikeluarkan dari proses `fit()` vectorizer (`holdout`) untuk mencegah kebocoran data (*data leakage*).

| Skenario / Konfigurasi | Parameter | Precision@5 (Utama, n=12) | Precision@3 (Top-3) | Catatan Dampak |
| --- | --- | ---: | ---: | --- |
| **`unigram`** (baseline 1) | `ngram_range=(1,1)`, `sublinear_tf=False`, `name_weight=1` | `0,9333` | `0,9444` | Meleset di Top-3 pada `M0009` & `M0049` dan 1 slot di `M0149`. |
| **`unigram-bigram`** (baseline 2) | `ngram_range=(1,2)`, `sublinear_tf=False`, `name_weight=1` | `0,9333` | `0,9722` | Bigram menaikkan Top-3 (`0,9722`), namun belum melampaui `0,9333` di P@5. |
| **`unigram-tuned`** | `ngram_range=(1,1)`, `sublinear_tf=True`, `name_weight=2` | `0,9333` | `1,0000` | Tuning mengangkat Top-3 ke `1,0000`, namun masih meleset 1 slot pada `M0049`. |
| **`unigram-bigram-tuned`** *(Terpilih)* | `ngram_range=(1,2)`, `sublinear_tf=True`, `name_weight=2` | **`0,9500`** | **`1,0000`** | **Mengungguli seluruh 3 konfigurasi lain di P@5 (`0,9500`) dan meraih P@3 sempurna (`1,0000`, 36/36 posisi teratas relevan)** sekaligus mempertahankan frasa dua kata (`semi boxy`, `shadow plaid`, `mini kanvas`, `lengan pendek`). |

### Rincian per Kueri Utama (kandidat sejenis ≥ 5, n = 12)

| ID | Produk Uji | Jenis | `unigram` | `unigram-bigram` | `unigram-tuned` | `unigram-bigram-tuned` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `M0001` | Flanel Jaket Combination Leather Leomord | `jaket` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0009` | Longshirt Stripe Salur Pink | `kemeja stripe` | 0,80 | 0,80 | 1,00 | 1,00 |
| `M0049` | Zipper Shirt Stripe Wabash Pendek | `kemeja stripe` | 1,00 | 1,00 | 0,80 | 1,00 |
| `M0012` | Fleece Shortpants Halus | `celana` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0018` | Reguler Tshirt 20s Chaos Black | `t-shirt` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0085` | Tshirt New Article 2024 Hand Eyes Star Black | `t-shirt` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0092` | Reguler Tshirt 24s Skull Blue Benhur | `t-shirt` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0004` | Flanel Veterano Semi Boxy Fit Worldwide Black White | `kemeja flanel` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0024` | Flanel Veterano Semi Boxy Fit Shadow Plaid | `kemeja flanel` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0039` | Flanel Veterano Dark Green Tebal Halus | `kemeja flanel` | 1,00 | 1,00 | 1,00 | 1,00 |
| `M0149` | Mini Kanvas Slingbag Cream | `tas` | 0,80 | 0,80 | 0,80 | 0,80 |
| `M0098` | Beanie Heat Black *(maks. 3 beanie sejenis)* | `topi` | 0,60 | 0,60 | 0,60 | 0,60 |
| **Rata-rata** | — | — | **0,9333** | **0,9333** | **0,9333** | **0,9500** |

### Laporan Terpisah Kueri Kategori Kecil (kandidat sejenis < 5, n = 4)

| ID | Produk Uji | Jenis | Kandidat | Relevan | Cocok (Semua Konfigurasi) |
| --- | --- | --- | ---: | ---: | ---: |
| `M0060` | Eau De Parfum 50ML Local | `parfum` | 4 | 4 | **4/4** |
| `M0016` | Kacamata Hitam Retro UV400 | `kacamata` | 4 | 4 | **4/4** |
| `M0101` | Hoodie Black Metal | `hoodie` | 1 | 1 | **1/1** |
| `M0008` | Buku Mulai Bisnis Dari Sekarang | `buku` | 0 | 0 | **0/0** |

---

## 3. Alasan Pemilihan Model

Konfigurasi **`unigram-bigram-tuned`** (`ngram_range=(1, 2)`, `sublinear_tf=True`, `name_weight=2`) dipertahankan sebagai model produksi (`v0.4.0`) karena mengungguli ketiga konfigurasi lainnya dengan **Precision@5 `0,9500`** dan **Precision@3 sempurna `1,0000`** (36/36 rekomendasi Top-3 relevan), serta lebih presisi membedakan sub-jenis produk (`Shortshirt Stripe` vs `Longshirt Stripe`, varian warna/potongan `Grow Up RedBlack` ↔ `Growup Black`, dan `Mini Kanvas Slingbag`).

```powershell
python -B recommender.py --catalog kubik_society_catalog.csv --inspect
python -B recommender.py --catalog kubik_society_catalog.csv --labels relevance.ds.pilot.json
```
