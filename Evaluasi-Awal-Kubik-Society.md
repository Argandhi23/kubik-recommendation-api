# Evaluasi Awal Rekomendasi Produk Kubik Society

Capstone A26-CS077 · 16 November 2026 · Penilaian awal yang dapat ditinjau bersama tim.

Kedua metode mencapai **Precision@5 sebesar 0,40**. Masing-masing menemukan 14 rekomendasi yang sesuai dengan draf label dari 35 posisi. Untuk melanjutkan prototipe, pertahankan unigram sebagai pilihan sementara karena hasilnya setara dan hanya memakai kata tunggal.

## Hasil per produk

| Produk uji | ID Shopee | Alternatif sesuai label | Unigram cocok | Unigram–bigram cocok |
| --- | --- | ---: | ---: | ---: |
| Kaos Chaos Black 20s | `2933796476` | 4 | 4/5 | 4/5 |
| Kemeja Flanel Shadow Plaid | `45014939682` | 10 | 5/5 | 5/5 |
| Kemeja Stripe Salur Pink | `29041281204` | 1 | 1/5 | 1/5 |
| Jaket Flanel Wood | `52317562154` | 0 | 0/5 | 0/5 |
| Carabiner Biru | `42722151142` | 1 | 1/5 | 1/5 |
| Kacamata Retro Hitam | `17197136243` | 2 | 2/5 | 2/5 |
| Topi Broken Heart Biru | `18255673277` | 1 | 1/5 | 1/5 |

Dengan label ini, skor maksimum yang mungkin juga 14/35. Lima dari tujuh produk uji punya paling banyak dua alternatif relevan di katalog, termasuk jaket yang belum punya alternatif sejenis. Kedua metode mencapai semua kecocokan yang mungkin pada lima posisi. Pada saat yang sama, 21 posisi terisi produk di luar label. Contohnya, jaket flanel mendapat rekomendasi kemeja flanel karena sistem menangkap kata “flanel”. Hal ini bisa dibahas bersama tim sebagai dasar untuk menyaring jenis produk dan menampilkan daftar lebih pendek saat alternatif yang sesuai terbatas.

## Dasar penilaian awal

Penilaian memakai nama, kategori, dan atribut dalam katalog kerja, dengan sudut pandang pembeli yang mencari barang pengganti. Penilaian dibuat dari isi katalog sebelum menjalankan perbandingan. Draf ini menunggu tinjauan Faqih dan Shakyla. ID mengikuti kode Shopee.

| Produk uji | Alasan pemilihan alternatif |
| --- | --- |
| Kaos Chaos Black 20s | Kaos reguler katun 20s dengan model dan karakter bahan yang sebanding. |
| Kemeja Flanel Shadow Plaid | Kemeja flanel sebagai alternatif untuk tipe pakaian yang sama. |
| Kemeja Stripe Salur Pink | Longshirt stripe dari seri yang sama dengan warna berbeda. |
| Jaket Flanel Wood | Satu-satunya jaket pada katalog. Kemeja flanel berbeda jenis pakaian. |
| Carabiner Biru | Gantungan kunci carabiner dengan bentuk dan bahan sebanding. |
| Kacamata Retro Hitam | Kacamata retro bingkai kecil dengan fungsi dan spesifikasi serupa. |
| Topi Broken Heart Biru | Topi dari seri Broken Heart dengan warna berbeda. |

Katalog mencakup 31 produk. Kedua konfigurasi memakai tujuh produk uji dan kumpulan kandidat yang sama. Tujuh produk uji dikeluarkan saat membentuk kosakata dan bobot TF-IDF. Untuk setiap produk uji, produknya sendiri dikeluarkan dari hasil sehingga tersedia 30 kandidat. Precision@5 dihitung dengan membagi jumlah kecocokan per produk dengan lima, lalu mengambil rata-rata dari ketujuh hasil itu.

## Jalankan ulang

Dari folder `ai-prototype`, jalankan perintah berikut untuk memakai katalog lokal dan draf label yang sama.

```powershell
python -B recommender.py --catalog catalog.shopee.csv --labels relevance.shopee.pilot.json
```

Setelah tim menyepakati label, perbarui JSON dan jalankan perbandingan lagi. Hubungan ID Shopee ke ID website dikonfirmasi terpisah bersama Tafrih sebelum uji integrasi Laravel.



## Uji ulang dengan filter jenis produk

Katalog kerja kini memakai sepuluh jenis produk yang ditentukan dari nama dan kategori sumber. Mesin rekomendasi memakai jenis tersebut untuk menyaring kandidat, lalu mengurutkan produk yang punya kemiripan teks positif. Longshirt stripe pink dan hijau berada di kategori Shopee berbeda tetapi keduanya termasuk jenis kemeja stripe.

Dengan tujuh produk dan label uji yang sama, masing-masing konfigurasi kini mengembalikan 15 saran, turun dari 35. Jumlah kecocokan bertahan di 14. Saran di luar label turun dari 21 menjadi 1 karena filter jenis produk masih bisa meloloskan kaos di luar kriteria kaos reguler katun 20s. Precision@5 tetap 0,40 dengan penyebut lima per produk uji.

Jaket Flanel Wood menghasilkan daftar kosong. Kemeja Stripe Salur Pink menghasilkan satu alternatif, yaitu Stripe Salur Green. Unigram tetap menjadi pilihan sementara. Aturan ini telah diuji di mesin rekomendasi Python. Tinjauan jenis produk dan label oleh tim, pemetaan ID ke Laravel, serta pengujian HTTP masih diperlukan.

## Pembaruan evaluasi sesuai Project Plan (19 November 2026)

Dua perbaikan diterapkan di `recommender.py`:

1. **Praolah teks (`preprocess_text`)**: mengubah huruf menjadi kecil, menghapus tanda baca, menormalisasi beberapa variasi ejaan/typo (misalnya `vetrano` → `veterano`, `flannel` → `flanel`, `tshirt` → `kaos`), serta membuang stopword Bahasa Indonesia dan kata hubung umum.
2. **Pemisahan kueri dengan kandidat sejenis < 5**: sesuai *Rencana Pengujian* pada Project Plan, `evaluate()` kini menghitung jumlah kandidat berdasarkan `product_type` yang sama dan memisahkan kueri yang memiliki kurang dari lima kandidat sejenis dari rata-rata utama Precision@5.

### Rata-rata utama Precision@5 (kandidat sejenis ≥ 5, n = 2 kueri)

| Produk uji | ID Shopee | Kandidat sejenis | Relevan pada label | Unigram | Unigram–bigram |
| --- | --- | ---: | ---: | ---: | ---: |
| Kaos Chaos Black 20s | `2933796476` | 6 | 4 | 0,80 (4/5) | 0,80 (4/5) |
| Kemeja Flanel Shadow Plaid | `45014939682` | 10 | 5+ (10) | 1,00 (5/5) | 1,00 (5/5) |
| **Rata-rata utama** | — | — | — | **0,90** | **0,90** |

### Laporan terpisah kueri dengan kandidat sejenis < 5 (n = 5 kueri)

| Produk uji | ID Shopee | Kandidat sejenis | Relevan pada label | Unigram cocok | Unigram–bigram cocok |
| --- | --- | ---: | ---: | ---: | ---: |
| Kemeja Stripe Salur Pink | `29041281204` | 1 | 1 | 1/1 | 1/1 |
| Jaket Flanel Wood | `52317562154` | 0 | 0 | 0/0 | 0/0 |
| Carabiner Biru | `42722151142` | 1 | 1 | 1/1 | 1/1 |
| Kacamata Retro Hitam | `17197136243` | 2 | 2 | 2/2 | 2/2 |
| Topi Broken Heart Biru | `18255673277` | 1 | 1 | 1/1 | 1/1 |

**Keputusan sementara:** `unigram` tetap dipertahankan karena mencapai skor setara (`0,90` pada kueri utama dan seluruh kecocokan yang mungkin pada kueri kandidat kecil) dengan kompleksitas fitur lebih ringan. Evaluasi akhir akan dijalankan ulang menggunakan katalog bersih dan label relevansi resmi dari tim DS (Shakyla & Juli).
