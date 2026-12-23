# AAPL Stock Forecasting

Aplikasi web untuk visualisasi dan peramalan (forecasting) harga saham Apple Inc. (`AAPL`) menggunakan dataset historis bulanan (`aapl_monthly.csv`).

Awalnya proyek ini dibuat menggunakan **Streamlit (Python)**, lalu di-port ke **React + TypeScript (Vite)** untuk tampilan dan interaktivitas yang lebih baik.

## Struktur Repository

```text
aapl-stock-forecasting/
├── .devcontainer/       # Konfigurasi dev container
├── .streamlit/          # Konfigurasi tampilan Streamlit
├── src/                 # Source code aplikasi utama (React + TypeScript)
├── aapl_monthly.csv     # Dataset historis bulanan saham AAPL
├── app.py               # Versi Streamlit (Python)
├── index.html           # Entry point HTML (Vite)
├── metadata.json        # Metadata proyek
├── package.json         # Dependensi & scripts Node.js
├── requirements.txt     # Dependensi Python (untuk versi Streamlit)
├── tsconfig.json        # Konfigurasi TypeScript
└── vite.config.ts       # Konfigurasi Vite
```

## Cara Menjalankan

### 1. Versi React + TypeScript (Utama)

Pastikan sudah menginstall **Node.js**.

```bash
# Install dependensi
npm install

# Jalankan server development
npm run dev
```

Untuk build versi produksi:

```bash
npm run build
```

### 2. Versi Streamlit (Python)

Jika ingin menjalankan versi Python (`app.py`):

```bash
# Install dependensi Python
pip install -r requirements.txt

# Jalankan aplikasi Streamlit
streamlit run app.py
```

## Dataset

* File: `aapl_monthly.csv`
* Berisi data historis harga saham bulanan Apple Inc. (AAPL).

## Disclaimer

Proyek ini dibuat untuk tujuan **edukasi, eksplorasi data, dan portofolio**. Hasil peramalan bukan merupakan saran investasi atau rekomendasi finansial.
