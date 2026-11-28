# Replikasi Analisis Skripsi BBCA

Data dan kode untuk skripsi **"Pengaruh Beli Bersih Investor Asing dan Partisipasi Investor Asing terhadap Return Saham PT Bank Central Asia Tbk (BBCA) Periode 2020–2026"**, Frangky Pratama Sinurat (250201021176), S1 PJJ Manajemen, Universitas Siber Asia.

## Isi

| Folder | Isi |
|---|---|
| `data/raw/` | Data mentah: BBCA dari BEI (harga, volume, beli dan jual asing), IHSG dari Yahoo Finance, kurs JISDOR dari Bank Indonesia, kurs Yahoo IDR=X sebagai pembanding |
| `data/bbca_harian.csv` | Data harian gabungan hasil `code/susun_data.py` |
| `code/` | Skrip analisis (lihat urutan di bawah) |
| `out/` | Keluaran analisis: `hasil.json`, data 1.650 observasi, output statsmodels, gambar |
| `docs/` | Aplikasi browser untuk menjalankan ulang 23 langkah perhitungan dan mencocokkan 245 angka dengan naskah |

## Menjalankan analisis

```bash
pip install -r requirements.txt
python code/susun_data.py          # data mentah -> data/bbca_harian.csv (dengan jumlah kontrol)
python code/analisis.py .          # semua uji -> out/hasil.json, out/data_analisis.csv
python code/output_lampiran.py .   # output mentah statsmodels -> out/output_statistik.txt
python code/alternatif_nw.py .     # pembanding Newey-West (perlu paket arch)
python code/gambar.py .            # gambar -> out/fig/
```

Angka di naskah memakai statsmodels 0.15. Dengan statsmodels 0.14, statistik Breusch-Godfrey bawaan menjadi 22,49 (naskah 22,57) karena versi 0.14 memasukkan konstanta dua kali.

## Aplikasi

Aplikasi ada di folder `docs/` agar bisa diterbitkan dengan GitHub Pages (Settings → Pages → Deploy from a branch → `main` / `/docs`). Alamatnya: https://frangkypratama.github.io/skripsi/

```bash
python docs/periksa.py           # jalankan 23 langkah di Python biasa, cocokkan dengan naskah
python -m http.server -d docs      # lalu buka http://localhost:8000
```

Aplikasi memuat Python (Pyodide 0.27.2) dari CDN jsDelivr, jadi perlu internet. Halaman tidak bisa dibuka langsung dari berkas (`file://`) karena browser memblokir pengambilan `langkah.json` dan `mentah.json`.

Koefisien X1 bergulir tertinggi 2021–2024 (3,576) ditampilkan dengan pembulatan ke bawah (3,5) mengikuti penulisan subbab 4.3.5.
