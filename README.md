# Analisis Sentimen Ulasan Produk E-Commerce (PRDECT-ID)

Proyek Tugas Akhir Mata Kuliah **Pembelajaran Mesin** — Jalur C (Text Mining / NLP)

## Deskripsi

Notebook ini membangun sistem **analisis sentimen** (Positive/Negative) pada ulasan produk e-commerce menggunakan dataset **PRDECT-ID** (5.400 ulasan produk Tokopedia berbahasa Indonesia). Alur kerja mencakup eksplorasi data, pembersihan data, penanganan outlier, preprocessing teks, ekstraksi fitur TF-IDF, pelatihan & penyetelan tiga model klasifikasi, hingga evaluasi dan penyimpanan model.

## Alur Kerja (Pipeline)

```mermaid
flowchart TD
    A[" Load Dataset\nPRDECT-ID (5.400 ulasan)"] --> B["EDA\nDistribusi sentimen & panjang review"]
    B --> C["Cleaning\nHapus missing value & duplikat (-112 baris)"]
    C --> D["Outlier Handling\nIQR per kelas, 3xIQR (-92 baris)"]
    D --> E["Preprocessing Teks\nCase folding -> cleansing -> tokenisasi ->\nstopword removal -> stemming"]
    E --> F["Split Data\n80% latih / 20% uji (stratified)"]
    F --> G["Ekstraksi Fitur\nTF-IDF (unigram + bigram)"]
    G --> H["Modeling + GridSearchCV\nNaive Bayes | Logistic Regression | Linear SVM"]
    H --> I["Evaluasi\nAccuracy, F1, ROC-AUC, Confusion Matrix,\nBaseline, Error Analysis"]
    I --> J["Simpan Model\nmodel_sentimen_prdect_id.joblib"]
```

## Dataset

- **Sumber**: [PRDECT-ID: Indonesian Emotion Classification](https://www.kaggle.com/datasets/jocelyndumlao/prdect-id-indonesian-emotion-classification) (Kaggle)
- **Jumlah data mentah**: 5.400 ulasan
- **Kolom yang dipakai**: `Customer Review` (teks ulasan), `Sentiment` (Positive/Negative)
- Dataset diunduh otomatis via `kagglehub` saat notebook dijalankan (fallback: upload manual jika Kaggle tidak dapat diakses)

## Struktur Notebook

| Bagian | Isi |
|---|---|
| 1–2 | Memuat dataset & eksplorasi awal (distribusi sentimen, panjang review) |
| 4 | Cleaning data: hapus missing value & review duplikat |
| 5 | Penanganan outlier panjang review (metode IQR per kelas, 3×IQR) + boxplot |
| 6 | Preprocessing teks bertahap: case folding → hapus URL/mention/hashtag/angka/simbol → tokenisasi → stopword removal (negasi dipertahankan) → stemming (Sastrawi) |
| 7 | Pemodelan: split data 80/20, ekstraksi fitur TF-IDF, `GridSearchCV` (5-fold CV) untuk **Naive Bayes**, **Logistic Regression**, dan **Linear SVM** |
| 8 | Evaluasi: accuracy/precision/recall/F1, baseline pembanding, confusion matrix, ROC-AUC, fitur kata paling berpengaruh, analisis kesalahan prediksi, uji kalimat baru, simpan model |

## Model & Hasil

Tiga model dibandingkan menggunakan TF-IDF (unigram + bigram):

| Model | F1-macro (CV) | F1-macro (Uji) | ROC-AUC (Uji) |
|---|---|---|---|
| Naive Bayes | 0.9462 | 0.9470 | 0.9908 |
| Logistic Regression | 0.9488 | 0.9450 | 0.9901 |
| **Linear SVM (terbaik)** | **0.9527** | **0.9461** | **0.9913** |

Model terbaik dipilih berdasarkan skor F1-macro validasi silang (bukan skor data uji), untuk menjaga keadilan evaluasi.

### Perbandingan Visual F1-macro

```mermaid
xychart-beta
    title "Perbandingan F1-macro Antar Model"
    x-axis ["Naive Bayes", "Logistic Regression", "Linear SVM"]
    y-axis "F1-macro" 0.9 --> 1.0
    bar "CV" [0.9462, 0.9488, 0.9527]
    bar "Uji" [0.9470, 0.9450, 0.9461]
```

> Jika GitHub/Colab tidak merender diagram di atas, lihat tabel pada bagian sebelumnya sebagai gantinya.

## Jumlah Data di Tiap Tahap

```mermaid
xychart-beta
    title "Jumlah Baris Data per Tahap Pembersihan"
    x-axis ["Data Mentah", "Setelah Cleaning", "Setelah Outlier Handling"]
    y-axis "Jumlah Baris" 5000 --> 5500
    bar [5400, 5288, 5196]
```

## Cara Menjalankan

1. Buka notebook di Google Colab.
2. Jalankan seluruh sel secara berurutan (**Runtime → Run all**).
3. Saat proses download dataset, notebook akan otomatis mengambil dari Kaggle. Jika gagal, akan muncul tombol upload — unggah file `PRDECT-ID Dataset.csv` secara manual.
4. Tahap stemming (bagian 6.9) memakan waktu ±3–6 menit karena memproses seluruh kata unik dalam dataset.
5. Di akhir notebook, model terbaik akan otomatis tersimpan dan terunduh sebagai `model_sentimen_prdect_id.joblib`, beserta `hasil_evaluasi_model.csv`.

## Dependensi

```
pandas, numpy, matplotlib, scikit-learn, Sastrawi, kagglehub, joblib
```

Instalasi library khusus dilakukan otomatis di sel pertama notebook:
```python
!pip -q install Sastrawi kagglehub
```

## Menggunakan Model yang Sudah Disimpan

```python
import joblib

model = joblib.load("model_sentimen_prdect_id.joblib")
model.predict(["barang bagus kirim cepat jual ramah"])  # contoh teks yang SUDAH dipreprocessing
```

> **Catatan**: Teks baru harus melewati preprocessing yang sama persis seperti data latih (lihat fungsi `preprocess_teks` di bagian 8.6) sebelum diprediksi.
