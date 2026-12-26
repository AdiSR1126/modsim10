# Simulasi Pertumbuhan Pengguna Spotify dengan Runge-Kutta Orde 4

Tugas Akhir 10 Praktikum Pemodelan dan Simulasi (Modul 10).

- **Nama:** Adi Saepul Ramadan
- **NIM:** 301240056
- **Kelas:** 5A

## Deskripsi

Jumlah pengguna aktif bulanan (MAU) Spotify dimodelkan dengan pertumbuhan logistik:

`dP/dt = r P (1 - P/K)`

Persamaan ini diselesaikan dengan **Runge-Kutta orde 4 yang ditulis manual** (tanpa `scipy.integrate`), lalu parameter `r` dan `K` dituning, baik manual (trial and error) maupun otomatis (grid search dan `scipy.optimize.curve_fit`), supaya kurva simulasi mendekati data asli.

## Dataset

DataHub, [Netflix, Disney+ and Spotify Subscribers](https://datahub.io/core/streaming-subscribers) (salinan di [GitHub](https://github.com/datasets/streaming-subscribers)). Angkanya diambil dari laporan perusahaan ke SEC. File `dataset.csv` adalah file aslinya (646 baris, 24 seri); yang dipakai hanya seri `spotify-monthly-active-users` (40 kuartal, 2016Q4 sampai 2026Q3, dalam juta pengguna).

## Isi repository

| File | Fungsi |
|---|---|
| `TA10_Simulasi_RK4_Pengguna_Spotify.ipynb` | Notebook: memuat data, RK4 manual, tuning parameter, grafik akhir, analisis error |
| `app.py` | Aplikasi web Streamlit (slider r, K, h, durasi; grafik data vs RK4; RMSE langsung) |
| `dataset.csv` | Dataset |
| `requirements.txt` | Dependensi |

## Cara menjalankan

```
pip install -r requirements.txt
streamlit run app.py
```

Notebook dapat dibuka dengan Jupyter atau Google Colab (upload `dataset.csv` bila diminta). Aplikasi juga bisa di-deploy gratis lewat Streamlit Community Cloud dengan menghubungkannya ke repository ini.

## Hasil singkat

- Hasil tuning: r sekitar 0,309 per tahun dan K sekitar 1.109 juta pengguna.
- RMSE terhadap data 8,65 juta (MAPE 1,66%), jauh lebih kecil dibanding garis lurus (22,75) dan eksponensial (51,42).
- Pada h = 0,25 tahun, galat maksimum RK4 terhadap solusi eksak sekitar 0,00004 juta, sedangkan Euler 9,48 juta.
