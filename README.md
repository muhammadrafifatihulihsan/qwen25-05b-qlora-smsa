# Pengaruh Rank Adaptasi terhadap Macro-F1 dan Konsumsi VRAM pada Klasifikasi Sentimen Bahasa Indonesia Menggunakan Model Bahasa Kecil Terkuantisasi

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu121-ee4c2c.svg)](https://pytorch.org/)
[![PEFT](https://img.shields.io/badge/PEFT-0.14.0-yellow.svg)](https://github.com/huggingface/peft)
[![HuggingFace](https://img.shields.io/badge/Model-Qwen2.5--0.5B--Instruct-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Dataset](https://img.shields.io/badge/Dataset-IndoNLU%20SmSA-green.svg)](https://github.com/indobenchmark/indonlu)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Repositori resmi kode sumber, data eksperimen komputasional, artefak metrik pelatihan, dan naskah publikasi ilmiah untuk penelitian eksperimental parameter-efficient fine-tuning (PEFT) menggunakan **QLoRA** pada model bahasa decoder sub-miliar parameter (**Qwen2.5-0.5B-Instruct**) untuk tugas klasifikasi sentimen teks bahasa Indonesia di bawah batasan komputasi GPU 4 GB VRAM.

---

## Identitas Peneliti dan Konteks Akademik

Penelitian komputasional dan penyusunan naskah ilmiah ini dilaksanakan secara mandiri sebagai bagian dari pemenuhan luaran mata kuliah **Penulisan Ilmiah** pada Program Studi Informatika, Universitas Negeri Padang:

- **Peneliti / Penulis:** Muhammad Rafi Fatihul Ihsan
- **Nomor Induk Mahasiswa (NIM):** 24343016
- **Program Studi:** S1 Informatika
- **Departemen:** Teknik Elektronika
- **Fakultas:** Fakultas Teknik
- **Perguruan Tinggi:** Universitas Negeri Padang (UNP), Padang, Sumatera Barat, Indonesia
- **Mata Kuliah:** Penulisan Ilmiah (Kode: `INF1.62.7001` / Sesi: `20261343007`)
- **Dosen Pengampu:** Dr. Agariadne Dwinggo Samala, S.Kom., M.Pd.T.
- **Tahun Akademik:** 2026
- **Surel Kontak:** `muhammadrafifatihulihsan@gmail.com`

---

## 1. Latar Belakang dan Pertanyaan Penelitian

Penelitian mengenai adaptasi model bahasa besar (*Large Language Models* / LLM) sering kali berfokus pada arsitektur raksasa (7 miliar parameter ke atas) yang memerlukan infrastruktur komputasi *cloud* berskala besar. Namun, dalam skenario implementasi lokal, *edge computing*, serta komputasi akademis di perangkat personal, model bahasa kecil (*Small Language Models* / SLM) berukuran sub-miliar parameter menjadi alternatif yang jauh lebih hemat energi dan berbiaya rendah.

Meskipun demikian, terdapat celah empiris mengenai perilaku adaptasi berbasis peringkat rendah (*Low-Rank Adaptation* / LoRA) dan kuantisasi 4-bit (*Quantized Low-Rank Adaptation* / QLoRA) pada model decoder berukuran ~500 juta parameter untuk bahasa non-Inggris berkosakata informal tinggi seperti bahasa Indonesia:
1. **RQ1 (Kinerja Klasifikasi):** Bagaimana perubahan rank adaptasi ($r \in \{4, 8, 16, 32\}$) memengaruhi Macro-F1 validasi dan stabilitas F1 pada setiap kelas sentimen (positif, netral, negatif)?
2. **RQ2 (Biaya Komputasi):** Berapa konsumsi memori grafis fisik (puncak VRAM teralokasi dan terpesan) serta durasi pelatihan yang dibutuhkan pada GPU 4 GB VRAM pada setiap tingkatan rank?
3. **RQ3 (Validasi Independen):** Seberapa jauh konfigurasi rank terpilih mampu melampaui performa model tanpa adaptasi (*zero-shot*) dan prediktor batas bawah (*majority baseline*) pada partisi data uji independen?

---

## 2. Metodologi Eksperimen dan Desain Komputasi

Eksperimen dirancang sebagai studi empiris satu faktor terkontrol dengan nilai rank adaptasi sebagai variabel bebas. Seluruh protokol pengambilan keputusan dibekukan secara apriori sebelum evaluasi data uji dibuka untuk mencegah terjadinya *data leakage* dan bias optimasi (*p-hacking*).

### Spesifikasi Perangkat Keras dan Perangkat Lunak
- **Kartu Grafis (GPU):** NVIDIA GeForce RTX 3050 Laptop GPU 4 GB VRAM (3.902 MiB terbaca oleh CUDA)
- **Prosesor (CPU):** AMD Ryzen 5 / x86_64
- **Sistem Operasi:** Microsoft Windows 11 Home 64-bit
- **Lingkungan Python:** Python 3.10+ / PyTorch 2.5.1+cu121
- **Pustaka Utama:** Hugging Face `transformers` 4.49.0, `peft` 0.14.0, `bitsandbytes` 0.45.3.post2, `accelerate` 1.4.0

### Konfigurasi Model dan QLoRA
- **Model Dasar:** `Qwen/Qwen2.5-0.5B-Instruct` (494 juta parameter dasar)
- **Kuantisasi Bobot Dasar:** 4-bit NormalFloat (NF4), *double quantization* aktif, tipe data komputasi FP16
- **Modul Target LoRA:** Proyeksi kueri dan nilai (`q_proj`, `v_proj`) pada seluruh 24 lapisan perhatian (*attention layers*)
- **Rasio Penskalaan:** $\alpha / r = 2$ konstan ($\alpha = 2 \times r$)
- **Dropout Adaptor:** 0,05
- **Optimiser:** AdamW 8-bit (`bitsandbytes`) dengan laju pembelajaran (*learning rate*) $2 \times 10^{-4}$
- **Penjadwalan Pelatihan:** 3 epoch, ukuran mikro-batch 1, akumulasi gradien 16 langkah (ukuran batch efektif = 16), batas panjang urutan 256 token
- **Replikasi:** 3 seed acak independen (Seed 42, Seed 123, Seed 2026) untuk setiap rank perlakuan $\rightarrow$ 15 run total (12 run protokol + 3 run eksplorasi post-hoc).

### Dataset SmSA IndoNLU dan Partisi Data
- **Sumber Data:** Korpus *Indonesian Sentiment Analysis* (SmSA) dari IndoNLU benchmark (Wilie et al., 2020) dengan 3 kelas sentimen (Positif, Netral, Negatif).
- **Himpunan Latih:** Dipangkas menjadi subset 2.000 baris dengan teknik *stratified sampling* (seed 2026) guna menyesuaikan batas komputasi personal dan mencegah kejenuhan data.
- **Himpunan Validasi:** 1.260 baris utuh.
- **Himpunan Uji Independen:** 500 baris utuh (disimpan terisolasi dan hanya dievaluasi satu kali pada rank terpilih).

---

## 3. Hasil Empiris dan Analisis Mendalam

### 3.1 Kinerja Klasifikasi Data Validasi (Macro-F1 dan F1 per Kelas)

Hasil agregasi dari 15 run pelatihan (rata-rata dan simpangan baku antarseed) disajikan pada tabel berikut:

| Rank ($r$) | Status Eksperimen | Parameter Terlatih | Macro-F1 Validasi | Simpangan Baku (SD) | F1 Negatif | F1 Netral | F1 Positif | Ukuran Adaptor |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **r4** | Protokol Apriori | 270.336 (0,05%) | 0,8159 | 0,0141 | 0,8486 | 0,6737 | 0,9254 | 1,03 MiB |
| **r8** | Protokol Apriori | 540.672 (0,11%) | 0,8352 | 0,0014 | 0,8556 | 0,7217 | 0,9283 | 2,06 MiB |
| **r16** | Protokol Apriori | 1.081.344 (0,22%) | 0,8404 | 0,0054 | 0,8597 | 0,7315 | 0,9301 | 4,13 MiB |
| **r32** | **Protokol Terpilih** | **2.162.688 (0,44%)** | **0,8544** | **0,0053** | **0,8678** | **0,7620** | **0,9334** | **8,25 MiB** |
| *r64\** | *Eksplorasi Post-Hoc* | 4.325.376 (0,87%) | 0,8648 | 0,0022 | 0,8739 | 0,7829 | 0,9376 | 16,50 MiB |

*\*Catatan: rank 64 dijalankan sebagai uji eksplorasi post-hoc untuk mengamati dinamika kurva di luar batas protokol, bukan sebagai kandidat seleksi apriori.*

![Trade-off Macro-F1 dan Memori GPU](docs/figures/gambar_tradeoff.png)

### 3.2 Profil Konsumsi Memori VRAM dan Waktu Komputasi

Salah satu temuan paling krusial dalam penelitian ini adalah disparitas antara **memori tensor aktif teralokasi (*peak allocated memory*)** dan **memori penyangga CUDA (*peak reserved memory*)**:

| Rank ($r$) | Puncak Alokasi Fisik (Allocated) | Puncak Penyangga CUDA (Reserved) | Rentang Reserved Antar-Seed | Durasi Rata-rata per Run |
|:---:|:---:|:---:|:---:|:---:|
| **r4** | 1.386,2 MiB | 3.284,7 MiB | 2.806,0 – 3.524,0 MiB | 24,8 menit |
| **r8** | 1.391,7 MiB | 3.286,7 MiB | 3.010,0 – 3.562,0 MiB | 25,0 menit |
| **r16** | 1.397,3 MiB | 3.292,7 MiB | 2.946,0 – 3.550,0 MiB | 25,2 menit |
| **r32** | **1.402,8 MiB** | **3.302,7 MiB** | **3.010,0 – 3.668,0 MiB** | **25,0 menit** |
| *r64\** | 1.423,5 MiB | 3.326,0 MiB | 2.902,0 – 3.750,0 MiB | 24,9 menit |

![Performa F1 per Kelas menurut Rank](docs/figures/gambar_f1_kelas.png)

#### Temuan Mekanistik Konsumsi Memori:
1. **Stabilitas Alokasi Tensor Aktif:** Peningkatan parameter terlatih sebesar delapan kali lipat (dari 270 ribu pada $r=4$ ke 2,16 juta pada $r=32$) hanya menambah alokasi memori tensor aktif sebesar **16,6 MiB** (kenaikan hanya 1,2%). Hal ini membuktikan proposisi teoretis Dettmers et al. (2023) bahwa pada batch kecil, memori GPU didominasi oleh *frozen base weights* terkuantisasi 4-bit dan *activation caching*, bukan oleh bobot adaptor.
2. **Fragmentasi CUDA Caching Allocator:** Fluktuasi memori *reserved* yang mencapai rentang ratusan megabyte antar-run merupakan akibat mekanisme alokasi blok memori dinamis PyTorch CUDA saat menangani kalimat-kalimat dengan panjang token bervariasi dalam urutan acak *dataloader*.
3. **Batas Ketahanan GPU 4 GB:** Pada uji *post-hoc* $r=64$, satu run menyentuh puncak memori terpesan sebesar 3.750 MiB (91,6% dari kapasitas fisik VRAM). Hal ini menegaskan bahwa rank 32 adalah batas aman tertinggi untuk operasional produksi yang stabil tanpa risiko error *Out-Of-Memory* (OOM).

### 3.3 Keputusan Seleksi Rank Adaptasi

Aturan apriori yang dibekukan menyatakan: *Pilih rank terkecil yang nilai Macro-F1 validasinya berada dalam batas toleransi $\Delta \le 0,0100$ dari konfigurasi terbaik*.
- Konfigurasi protokol terbaik: **rank 32** (Macro-F1 = 0,8544).
- Pesaing terdekat: **rank 16** (Macro-F1 = 0,8404), dengan selisih $\Delta = 0,0140$.
- Karena selisih $\Delta = 0,0140 > 0,0100$, toleransi tidak terpenuhi. Oleh karena itu, **rank 32 terpilih secara definitif** sebagai konfigurasi final untuk dievaluasi pada data uji.

---

## 4. Evaluasi Data Uji Independen dan Analisis Kesalahan

### 4.1 Perbandingan Kinerja pada Himpunan Uji (500 Sampel)

Setelah konfigurasi rank 32 dibekukan, partisi data uji dibuka satu kali untuk menguji keabsahan generalisasi model:

| Kondisi Pengujian | Macro-F1 Uji | Simpangan Baku (SD) | F1 Negatif | F1 Netral | F1 Positif |
|---|:---:|:---:|:---:|:---:|:---:|
| **Zero-shot (Model Dasar Tanpa Adaptasi)** | 0,2673 | — | 0,4870 | 0,3150 | 0,0000 |
| **Prediktor Kelas Mayoritas (Batas Bawah)** | 0,1959 | — | 0,0000 | 0,0000 | 0,5876 |
| **Adaptor QLoRA Rank 32 (Seed 42)** | 0,8323 | — | 0,9108 | 0,7066 | 0,8796 |
| **Adaptor QLoRA Rank 32 (Seed 123)** | 0,8333 | — | 0,9060 | 0,7108 | 0,8831 |
| **Adaptor QLoRA Rank 32 (Seed 2026)** | 0,8267 | — | 0,8952 | 0,7006 | 0,8842 |
| **Rata-rata Adaptor QLoRA Rank 32** | **0,8308** | **0,0036** | **0,9040** | **0,7060** | **0,8823** |

![Confusion Matrix Rank Terpilih](docs/figures/gambar_confusion.png)

### 4.2 Uji Signifikansi Statistik Bootstrap
- **Selisih Rata-rata terhadap Zero-shot:** $+0,5635$ poin Macro-F1.
- **Selang Kepercayaan Bootstrap 95% (2.000 replikasi):** $[0,5196;\; 0,6104]$.
- **Kesimpulan Inferensial:** Karena batas bawah selang kepercayaan ($+0,5196$) berada jauh di atas nol ($p < 0,001$), adaptasi QLoRA terbukti memberikan keunggulan performa yang kokoh dan bebas dari kebetulan statistik antarseed.

### 4.3 Analisis Kesalahan Linguistik (Error Analysis)
Dari 500 sampel data uji, tercatat **48 sampel (9,6%)** yang mengalami salah klasifikasi secara persisten pada ketiga seed sekaligus:
- **Distribusi Kesalahan:**
  - Kelas Netral: **28 sampel** (mencakup **58,3%** dari seluruh kesalahan bersama).
  - Kelas Negatif: 11 sampel (22,9%).
  - Kelas Positif: 9 sampel (18,8%).
- **Etiologi Linguistik Bahasa Indonesia:**
  Kegagalan model pada kelas netral bersumber dari sifat korpus ulasan informal bahasa Indonesia yang kerap menggunakan **konstruksi konsesif dan kata sifat bipolar berlawanan** dalam satu kalimat (contoh: *"pelayanan staf ramah namun kebersihan toilet sangat mengecewakan"*). Arsitektur decoder autoregresif menunjukkan kecenderungan terbias (*recency bias*) oleh segmen akhir kalimat, sehingga ulasan netral sering salah dipetakan menjadi sentimen positif atau negatif murni.

---

## 5. Struktur Berkas Repositori

```text
qwen25-05b-qlora-smsa/
├── configs/
│   └── config.json              # Hyperparameter apriori yang dibekukan
├── data/
│   └── processed/               # Partisi SmSA latih (2k), validasi (1.2k), uji (500)
├── src/
│   ├── 01_download_data.py      # Pustaka pengunduh korpus IndoNLU SmSA
│   ├── 02_prepare_data.py       # Stratified sampling dan audit duplikasi teks
│   ├── 03_download_model.py     # Prapengunduhan bobot Qwen2.5-0.5B-Instruct
│   ├── 05_run_pilot.py          # Uji kelayakan VRAM dan verifikasi alokasi
│   ├── 06_run_all.py            # Runner eksekusi 12 run protokol eksperimen
│   ├── 07_aggregate.py          # Agregasi metrik validasi dan pembekuan rank 32
│   └── 08_final_test.py         # Evaluasi data uji satu kali & inferensi baseline
├── analysis/
│   ├── buat_readme.py           # Generator ringkasan otomatis
│   └── olah_hasil_js10.py       # Generator grafik analitik dan tabel agregat
├── results/
│   ├── tabel_agregat.csv        # Rekapitulasi kuantitatif seluruh metrik per rank
│   ├── hasil_uji.json           # Log lengkap evaluasi uji, bootstrap, dan zero-shot
│   ├── rank_terpilih.json       # Dokumen audit keputusan pembekuan rank
│   └── pred_uji.csv             # Log prediksi rinci 500 sampel uji pada 3 seed
├── runs/
│   └── r*_s*/hasil.json         # Artefak metrik loss, VRAM, dan F1 15 run lengkap
├── docs/
│   ├── figures/                 # Visualisasi grafik resolusi tinggi (PNG)
│   │   ├── gambar_tradeoff.png
│   │   ├── gambar_f1_kelas.png
│   │   ├── gambar_confusion.png
│   │   ├── gambar_parameter.png
│   │   └── gambar1_js13.png     # Gambar komparasi komprehensif Jobsheet 13
│   └── paper/                   # Dokumen naskah ilmiah dan laporan tugas lengkap
│       ├── JS13_24343016_MuhammadRafiFatihulIhsan_Tugas.pdf
│       ├── JS13_24343016_MuhammadRafiFatihulIhsan_Tugas.docx
│       ├── naskah_v1_sebelum_sunting.pdf
│       ├── naskah_v1_sebelum_sunting.docx
│       ├── naskah_v2_hasil_suntingan.pdf
│       └── naskah_v2_hasil_suntingan.docx
├── qwen25-05b-qlora-smsa.ipynb  # Notebook Google Colab lengkap siap eksekusi
├── CITATION.cff                 # Format sitasi akademik repositori riset
├── requirements.txt             # Dependensi pustaka Python
└── README.md                    # Dokumentasi komprehensif repositori ini
```

---

## 6. Panduan Menjalankan Eksperimen Mandiri (Reproducibility)

### Prasyarat Sistem
- Python 3.10 atau lebih tinggi
- Kartu grafis NVIDIA dengan minimal 4 GB VRAM dan dukungan CUDA 12.1+

### Langkah Instalasi dan Eksekusi
```bash
# 1. Kloning repositori ini
git clone https://github.com/muhammadrafifatihulihsan/qwen25-05b-qlora-smsa.git
cd qwen25-05b-qlora-smsa

# 2. Pasang PyTorch dengan dukungan CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Pasang seluruh dependensi proyek
pip install -r requirements.txt

# 4. Unduh data dan siapkan partisi terstratifikasi
python src/01_download_data.py
python src/02_prepare_data.py

# 5. Jalankan uji pilot memori
python src/05_run_pilot.py

# 6. Jalankan seluruh run protokol eksperimen (rank 4, 8, 16, 32 pada 3 seed)
python src/06_run_all.py

# 7. Lakukan agregasi metrik validasi dan pembekuan rank terpilih
python src/07_aggregate.py

# 8. Buka dan evaluasi himpunan data uji independen
python src/08_final_test.py

# 9. Hasilkan grafik dan tabel visualisasi analitik
python analysis/olah_hasil_js10.py
```

*Alternatif Cloud:* Anda juga dapat menjalankan alur komputasional secara langsung tanpa konfigurasi lokal menggunakan buku kerja Google Colab yang tersedia di `qwen25-05b-qlora-smsa.ipynb`.

---

## 7. Dokumen Publikasi Ilmiah Terkait

Berkas naskah lengkap hasil riset ini disertakan dalam folder `docs/paper/`:
1. **Laporan Lengkap Jobsheet 13:** [`docs/paper/JS13_24343016_MuhammadRafiFatihulIhsan_Tugas.pdf`](docs/paper/JS13_24343016_MuhammadRafiFatihulIhsan_Tugas.pdf)  
   *Memuat laporan 39 halaman yang menguraikan evaluasi substantif, audit kebahasaan, catatan revisi, jawaban soal pengayaan, serta rekapitulasi data empiris 15 run.*
2. **Naskah Versi 2 (Siap Publikasi):** [`docs/paper/naskah_v2_hasil_suntingan.pdf`](docs/paper/naskah_v2_hasil_suntingan.pdf)  
   *Artikel ilmiah lengkap 12 halaman yang memuat struktur IMRAD baku (Abstrak, Pendahuluan, Metode, Hasil, Pembahasan, Simpulan, dan 20 Daftar Pustaka berformat APA 7th Edition).*
3. **Naskah Versi 1 (Draf Pembanding):** [`docs/paper/naskah_v1_sebelum_sunting.pdf`](docs/paper/naskah_v1_sebelum_sunting.pdf)  
   *Draf naskah awal sebelum melalui siklus penyuntingan substantif dan kebahasaan.*

---

## 8. Sitasi dan Lisensi

Jika Anda menggunakan kode program, konfigurasi hyperparameter, atau data empiris dari repositori ini untuk keperluan riset lanjutan atau sitasi akademik, silakan merujuk pada format berikut:

### Format APA 7th Edition
> Ihsan, M. R. F. (2026). *qwen25-05b-qlora-smsa: Pengaruh rank adaptasi QLoRA terhadap Macro-F1 dan konsumsi VRAM pada klasifikasi sentimen bahasa Indonesia* [Repositori kode sumber dan dataset eksperimen]. GitHub. https://github.com/muhammadrafifatihulihsan/qwen25-05b-qlora-smsa

### Format BibTeX
```bibtex
@software{Ihsan_qwen25_05b_qlora_smsa_2026,
  author       = {Muhammad Rafi Fatihul Ihsan},
  title        = {{qwen25-05b-qlora-smsa: Pengaruh Rank Adaptasi QLoRA terhadap Macro-F1 dan Konsumsi VRAM pada Klasifikasi Sentimen Bahasa Indonesia}},
  month        = nov,
  year         = {2026},
  publisher    = {GitHub},
  version      = {1.1.0},
  url          = {https://github.com/muhammadrafifatihulihsan/qwen25-05b-qlora-smsa}
}
```

### Lisensi
- **Kode Program:** Berlisensi [MIT License](LICENSE).
- **Model Dasar:** Qwen2.5-0.5B-Instruct berlisensi di bawah ketentuan resmi [Apache 2.0 License](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- **Dataset SmSA:** Merupakan bagian dari *IndoNLU Benchmark* (Wilie et al., 2020) yang tunduk pada ketentuan lisensi akademis aslinya.
