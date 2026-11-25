# Evaluasi Model Rekomendasi pada Katalog Master DS Final (`kubik_society_catalog.csv`)

Capstone Asah 2026 · Tim **A26-CS077** · 25 November 2026 · Evaluasi pada **119 produk unik** katalog master final tim DS (`M0001`–`M0119`, `0` kategori `Lainnya`, `0` *false match*).

---

## 1. Analisis Keseimbangan Kelas & Kelengkapan Data (Side Quest)

Dari hasil pemeriksaan otomatis (`python recommender.py --catalog kubik_society_catalog.csv --inspect`):

- **Total produk:** `119` (`M0001`–`M0119`: `21` Shopee & TikTok, `10` Shopee saja, `88` TikTok saja).
- **Jumlah jenis produk (`product_type`):** `17` jenis produk (langsung terstandarisasi oleh tim DS, `0` kategori `Lainnya`).
- **Rasio ketidakseimbangan kelas (*imbalance ratio*):** **`44,0 : 1`** (`kemeja flanel`: 44 produk vs `buku`/`kemasan`/`polo shirt`/`cardigan knitwear`/`pin`: 1 produk).
- **Kelengkapan deskripsi bersih (setelah pembuangan boilerplate toko & size chart berulang):** **`18 / 119` (15,1%)** terisi, sedangkan **`101 / 119` (84,9%)** kosong — memperkuat kebutuhan bisnis fitur Generator Draf Deskripsi Gemini pada dashboard admin.

| Kelompok | Jenis produk (`product_type`) | Jumlah produk | Kandidat sejenis | Perlakuan pada evaluasi |
| --- | --- | ---: | ---: | --- |
| **Memenuhi syarat (≥ 5 kandidat)** | `kemeja flanel` | 44 | 43 | Masuk rata-rata utama Precision@5 |
| | `t-shirt` | 26 | 25 | Masuk rata-rata utama Precision@5 |
| | `jaket` | 8 | 7 | Masuk rata-rata utama Precision@5 |
| | `kemeja stripe` | 7 | 6 | Masuk rata-rata utama Precision@5 |
| | `celana` | 7 | 6 | Masuk rata-rata utama Precision@5 |
| **Kategori kecil (< 5 kandidat)** | `gantungan kunci`, `topi`, `parfum` | 4 | 3 | Dilaporkan terpisah |
| | `kacamata`, `kemeja` | 3 | 2 | Dilaporkan terpisah |
| | `tas`, `hoodie` | 2 | 1 | Dilaporkan terpisah |
| | `kemasan`, `buku`, `polo shirt`, `cardigan knitwear`, `pin` | 1 | 0 | Dilaporkan terpisah |

**Penanganan ketidakseimbangan kelas:**
1. Penyaringan kandidat berbasis `product_type` agar kelas mayoritas (`kemeja flanel` 44 produk, `t-shirt` 26 produk) tidak menenggelamkan kelas minoritas dan tidak muncul saran lintas jenis (misalnya parfum disarankan hoodie).
2. Evaluasi memisahkan kueri kategori kecil (`< 5` kandidat sejenis) dari rata-rata utama Precision@5 sesuai *Rencana Pengujian* Project Plan agar metrik tidak bias turun secara artifisial.

---

## 2. Perbandingan Model & Tuning Hyperparameter (10 Kueri Utama, Holdout)

Seluruh 14 kueri pada [relevance.ds.pilot.json](relevance.ds.pilot.json) (10 kueri utama across 5 kategori besar + 4 kueri kategori kecil) dikeluarkan dari proses `fit()` vectorizer (`holdout`) untuk mencegah kebocoran data (*data leakage*).

| Skenario / Konfigurasi | Parameter | Precision@5 (Utama, n=10) | Precision@3 (Top-3) | Catatan Dampak |
| --- | --- | ---: | ---: | --- |
| *Ablation awal: tanpa buang boilerplate toko* | `unigram` / `unigram-bigram` | `0,70` | — | Teks catatan retur/unboxing Shopee menurunkan kualitas pada produk Shopee. |
| **`unigram`** (baseline 1) | `ngram_range=(1,1)`, `sublinear_tf=False`, `name_weight=1` | `0,82` | `0,93` | Pembersihan katalog DS + boilerplate menaikkan P@5 menjadi `0,82`. |
| **`unigram-bigram`** (baseline 2) | `ngram_range=(1,2)`, `sublinear_tf=False`, `name_weight=1` | `0,82` | `0,87` | Bigram menaikkan `M0004` (`0,60` → `0,80`), namun tanpa tuning menurunkan `M0049`. |
| **`unigram-tuned`** | `ngram_range=(1,1)`, `sublinear_tf=True`, `name_weight=2` | `0,82` | `0,93` | Stabil di P@5 `0,82` dan P@3 `0,93`. |
| **`unigram-bigram-tuned`** *(Terpilih)* | `ngram_range=(1,2)`, `sublinear_tf=True`, `name_weight=2` | **`0,84`** | **`0,97`** | **P@5 tertinggi (`0,84`) sekaligus P@3 tertinggi (`0,9667`, 29/30 posisi teratas relevan!)**; unggul dari seluruh konfigurasi lain. |

### Rincian per Kueri Utama (kandidat sejenis ≥ 5, n = 10)

| ID | Produk Uji | Jenis | `unigram` | `unigram-bigram` | `unigram-bigram-tuned` |
| --- | --- | --- | ---: | ---: | ---: |
| `M0001` | Flanel Jaket Combination Leather Wood Cream | `jaket` | 0,80 | 0,80 | 0,80 |
| `M0009` | Longshirt Stripe Salur Pink | `kemeja stripe` | 0,60 | 0,60 | 0,60 |
| `M0049` | Zipper Shirt Stripe Wabash Pendek | `kemeja stripe` | 0,40 | 0,20 | 0,40 |
| `M0012` | Fleece Shortpants Halus | `celana` | 1,00 | 1,00 | 1,00 |
| `M0018` | Reguler Tshirt 20s Chaos Black | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0085` | Tshirt New Article 2024 Hand Eyes Star Black | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0092` | Tshirt New Article 2024 Skull Blue Benhur | `t-shirt` | 1,00 | 1,00 | 1,00 |
| `M0004` | Flanel Veterano Worldwide Abstrak Black White | `kemeja flanel` | 0,60 | 0,80 | 0,80 |
| `M0024` | Flanel Veterano Shadow Plaid Tebal Halus | `kemeja flanel` | 1,00 | 1,00 | 1,00 |
| `M0039` | Flanel Veterano Dark Green Tebal Halus | `kemeja flanel` | 0,80 | 0,80 | 0,80 |
| **Rata-rata** | — | — | **0,82** | **0,82** | **0,84** |

### Laporan Terpisah Kueri Kategori Kecil (kandidat sejenis < 5, n = 4)

| ID | Produk Uji | Jenis | Kandidat | Relevan | Cocok (Semua Konfigurasi) |
| --- | --- | --- | ---: | ---: | ---: |
| `M0060` | Eau De Parfum 50ML Local | `parfum` | 3 | 3 | **3/3** |
| `M0016` | Kacamata Hitam Retro UV400 | `kacamata` | 2 | 2 | **2/2** |
| `M0101` | Hoodie Black Metal | `hoodie` | 1 | 1 | **1/1** |
| `M0008` | Buku Mulai Bisnis Dari Sekarang | `buku` | 0 | 0 | **0/0** |

---

## 3. Alasan Pemilihan Model

Konfigurasi **`unigram-bigram-tuned`** (`ngram_range=(1, 2)`, `sublinear_tf=True`, `name_weight=2`) dipilih sebagai model produksi karena meraih **Precision@5 tertinggi (`0,84`)** sekaligus **Precision@3 tertinggi (`0,97`, 29/30 posisi teratas relevan)** setelah pembersihan final Master Katalog DS (penghapusan *false match*, duplikat, dan pemisahan seluruh kategori `Lainnya`).

```powershell
python -B recommender.py --catalog kubik_society_catalog.csv --inspect
python -B recommender.py --catalog kubik_society_catalog.csv --labels relevance.ds.pilot.json
```
