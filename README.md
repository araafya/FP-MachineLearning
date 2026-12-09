# 🌾 Prediksi Hasil Panen Padi: Pendekatan Regresi Machine Learning

Final Project mata kuliah **Pembelajaran Mesin (Machine Learning)** — Group 10.

| Nama                                | NRP        | Skenario           |
| ----------------------------------- | ---------- | ------------------ |
| Maria Putu Evelyne Corena Puryatma  | 5054251011 | 5 (yield/ha)       |
| Rafa Rizki Aira Swala               | 5054251017 | 1A & 1B (replikasi) |
| Dinnetza Araafya Yudetti            | 5054251018 | 4 (seleksi fitur)  |
| A. Toriq Azhar                      | 5054251047 | 3 (tuning)         |
| Kadek Nathania Gavrila Astika       | 5054251050 | 2 (split & CV)     |

## TL;DR

- **Tugas:** regresi, memprediksi `Paddy yield (in Kg)` dari data lahan, pupuk, dan cuaca.
- **Dataset:** [UCI Paddy Dataset](https://archive.ics.uci.edu/dataset/1186/paddy+dataset) (Tamil Nadu, India), 2.789 baris × 45 kolom, tanpa missing value, **451 duplikat**.
- **Paper acuan:** Sitohang dkk., _Comparative Analysis of Machine Learning Regression Models for Paddy Yield Prediction_ (BIMA, doi [10.65780/bima.v1i3.17](https://doi.org/10.65780/bima.v1i3.17)). Hasilnya: LR terbaik dengan R² 0,9896.
- **Temuan kami:** angka paper bisa direplikasi, tapi R² 0,99 itu **hampir seluruhnya berasal dari `Hectares`**. Baseline naif "rata-rata yield per nilai Hectares" sudah setara atau lebih baik dari semua model. Kami memperbaiki metodologinya (duplikat, bug SVR, single split), lalu mengganti target menjadi **produktivitas (yield per hektar)**.

> ⚠️ Dataset berasal dari **India**, bukan Indonesia. Relevansinya adalah untuk konteks ketahanan pangan Indonesia.

## Latar Belakang

Padi adalah makanan pokok masyarakat Indonesia, sehingga ketersediaannya sangat penting untuk ketahanan pangan. Produksi padi dipengaruhi banyak faktor (cuaca, jenis tanah, pupuk), sehingga hasil panen sulit diperkirakan dengan cara konvensional. Prediksi yang akurat membantu petani dan pemerintah merencanakan produksi dan mengambil kebijakan pangan sebelum terjadi kekurangan.

## Dataset

- 2.789 baris, 44 fitur + 1 target. 8 fitur kategorikal (`Agriblock`, `Variety`, `Soil Types`, `Nursery`, 4 kolom arah angin).
- Kelompok fitur: lahan & tanaman, pembibitan, pemupukan, pengairan, temperatur, angin, kelembapan, dan `Trash`.
- Target: 5.410 – 38.814 kg (mean 22.518 kg), distribusi multimodal dengan **6 puncak, satu per nilai `Hectares` (1–6 ha)**. Tidak ada outlier.

**Temuan struktural dari EDA** (dasar semua keputusan di skenario):

1. **`Hectares` mendominasi target** (korelasi 0,995). Yield per hektar sangat stabil (≈ 5.985 ± 289 kg/ha).
2. **10 fitur input = Hectares × konstanta** (Seedrate, pupuk, pestisida, luas persemaian, dll.), jadi tidak membawa informasi baru.
3. **28 kolom cuaca hanya punya 6 profil unik**, tepat satu per `Agriblock`. Efek cuaca tidak bisa dipisahkan dari efek lokasi.
4. **Duplikat bocor ke test:** tanpa dedup, 150 dari 558 baris test (27%) identik dengan baris train.
5. **Data terurut per `Hectares`**, jadi CV **wajib di-shuffle** (`cv=5` tanpa shuffle menghasilkan R² negatif).
6. Nama kolom `'Hectares '` punya spasi di belakang, jadi selalu `data.columns.str.strip()`.

## Metodologi

```text
Load CSV → strip nama kolom
  → drop_duplicates()                       (sebelum split; kecuali Sk 1A yang meniru paper)
  → Target: kg (utama) / kg per ha (Sk 5)
  → Split / CV (random_state=42, CV selalu di-shuffle)
  → Pipeline: ColumnTransformer(StandardScaler numerik + OneHotEncoder kategorikal)
       → Model dibungkus TransformedTargetRegressor(StandardScaler)
  → Model: LR, KNN (kd_tree), DT, RF, SVR (+ Ridge di Sk 3)
  → Tuning: GridSearchCV hanya di data train
  → Evaluasi: MAE, MSE, RMSE, R² (CV dilaporkan mean ± std) + baseline naif
```

**Baseline baku `Naive (Hectares)`** = rata-rata target per nilai `Hectares` (`OneHotEncoder(['Hectares'])` + `LinearRegression`). Klaim "model X terbaik" hanya sah kalau mengalahkan baseline ini dengan selisih > 1 std CV.

**Keputusan `Trash`:** hasil utama semua skenario memakai 44 fitur (termasuk `Trash`). `Trash` berpotensi bocor kalau diukur setelah panen, jadi ditulis sebagai limitasi. Uji pembanding tanpa `Trash` di Sk 2 dan Sk 5 menunjukkan skornya tidak berubah (selisih < 1 std).

## Skenario & Hasil

| #      | Skenario                         | Notebook                                | Status |
| ------ | -------------------------------- | --------------------------------------- | ------ |
| 1A/1B  | Replikasi paper vs baseline bersih | `Modeling/01_baseline_paper.ipynb`     | ✅      |
| 2      | Proporsi split + Repeated K-Fold CV | `Modeling/02_split_and_cv.ipynb`       | ✅      |
| 3      | Hyperparameter tuning (GridSearchCV) | `Modeling/03_tuning.ipynb`            | ✅      |
| 4      | Seleksi fitur                    | `Modeling/04_feature_selection.ipynb`   | ✅      |
| 5 ⭐    | Target yield per hektar          | `Modeling/05_yield_per_ha.ipynb`        | ✅      |

### Skenario 1 — Replikasi paper (holdout 80:20, R²)

| Setup                                   | LR     | KNN    | DT     | RF     | SVR         | Naive (Hectares) |
| --------------------------------------- | ------ | ------ | ------ | ------ | ----------- | ---------------- |
| Paper                                   | 0,9896 | 0,9885 | 0,9888 | 0,9890 | **−0,0121** | –                |
| 1A: dengan duplikat, target mentah      | 0,9894 | 0,9908 | 0,9899 | 0,9903 | **−0,0097** | **0,9911**       |
| 1A + target scaling                     | 0,9894 | 0,9908 | 0,9899 | 0,9903 | 0,9904      | **0,9911**       |
| 1B: dedup + target scaling              | 0,9878 | 0,9889 | 0,9888 | 0,9890 | 0,9888      | **0,9895**       |

- Angka paper berhasil direplikasi, termasuk SVR yang "gagal".
- SVR gagal **hanya karena target tidak di-scale**. Setelah di-scale, R² 0,9904.
- Setelah dedup, semua skor turun dan **tidak ada model yang mengalahkan `Naive (Hectares)`**.

### Skenario 2 — Split & Repeated K-Fold CV

- Proporsi split 80:20 vs 70:30 hanya mengubah R² ≤ 0,0003, tapi **peringkat model berubah**.
- RepeatedKFold 5×3: KNN/DT/RF/SVR setara (R² 0,9899–0,9903, selisih < 1 std). **LR tidak pernah menang** di satu fold pun, jadi klaim paper "LR terbaik" tidak didukung.
- `Naive (Hectares)` 0,9909 ± 0,0012 (MAE 623 kg) tetap setara atau lebih baik dari semua model default.

### Skenario 3 — Hyperparameter tuning

| Model | Best params                                       | Test R² default → tuned | MAE (kg) default → tuned |
| ----- | ------------------------------------------------- | ----------------------- | ------------------------ |
| DT    | `max_depth=4, min_samples_leaf=1`                 | 0,9888 → **0,9902**     | 702 → 659                |
| RF    | `max_depth=4, min_samples_leaf=1, n_estimators=500` | 0,9890 → **0,9902**   | 696 → 657                |
| KNN   | `n_neighbors=10, weights=uniform`                 | 0,9889 → 0,9893         | 702 → 680                |
| SVR   | `C=1, gamma=0.01, epsilon=0.0003`                 | 0,9888 → 0,9890         | 764 → 698                |
| Ridge | `alpha=0.01`                                      | 0,9878 → 0,9879         | 768 → 768                |

- Tuning membantu, tapi peningkatannya kecil. Best params cenderung sederhana (pohon dangkal).
- Pada RepeatedKFold 5×3 (train): RF 0,9919 ≈ DT 0,9918 ≈ `Naive (Hectares)` 0,9913 ≈ SVR 0,9912 ≈ KNN 0,9912, **semua setara** (< 1 std). LR/Ridge terendah (0,9893).

### Skenario 4 — Seleksi fitur (RepeatedKFold 5×3)

| Set fitur                                 | Jumlah | RF R²  | Catatan                         |
| ----------------------------------------- | ------ | ------ | ------------------------------- |
| (a) Semua fitur                           | 44     | 0,9902 | –                               |
| (b) Tanpa 10 fitur redundan               | 34     | 0,9902 | KNN turun ke 0,9501             |
| (c) Compact: `Hectares, Agriblock, Variety, Soil Types, Nursery` | 5 | 0,9902 | KNN turun ke 0,9390 |

- **5 fitur esensial sudah cukup** untuk LR, DT, RF, SVR (setara dengan 44 fitur).
- KNN turun karena bobot `Hectares` di perhitungan jarak mengecil, bukan karena informasinya hilang.
- `Trash` dibuang dari set (c) karena kemungkinan diukur setelah panen, sehingga belum tersedia saat prediksi (lihat keputusan `Trash` di Metodologi).

### Skenario 5 ⭐ — Target yield per hektar

**5A / 5A-bis: model default, RepeatedKFold 5×3**

| Model              | R² (Hectares numerik) | R² (+ Hectares one-hot) | MAE kg/ha (numerik → one-hot) |
| ------------------ | --------------------- | ----------------------- | ----------------------------- |
| Naive (mean)       | −0,002                | –                       | 250,6                         |
| **Naive (Hectares)** | **0,493 ± 0,033**   | –                       | 162,1                         |
| LR                 | 0,360                 | **0,502**               | 183,6 → 161,8                 |
| KNN                | 0,406                 | 0,406                   | 173,2 → 173,2                 |
| DT                 | 0,380                 | 0,382                   | 178,5 → 178,4                 |
| RF                 | 0,405                 | 0,405                   | 175,4 → 175,4                 |
| SVR                | 0,459                 | 0,464                   | 161,5 → 159,4                 |

- Tidak ada model default yang mengalahkan `Naive (Hectares)`.
- Setelah efek luas lahan (yang tidak linear) ditangkap dengan one-hot, LR naik setara baseline. Fitur lain (lokasi/cuaca, varietas, tanah, persemaian) **hampir tidak menambah informasi**.
- Batas atas R² dengan fitur yang tersedia ≈ 0,59. R² ≈ 0,4–0,5 adalah **batasan data, bukan kegagalan model**.
- **5B (holdout 80:20 vs 70:30):** `Naive (Hectares)` tetap peringkat 1 di kedua split (R² 0,461 / 0,458), dan urutan model sama di 80:20, 70:30, dan CV. LR tidak pernah menang di satu fold pun.

**5C: tuning (GridSearchCV di train 80:20, grid diperluas 1× kalau best param di ujung)**

| Model | Best params | R² RepeatedKFold 5×3 (train) | R² test 80:20 | MAE test (kg/ha) |
| ----- | ----------- | ---------------------------- | ------------- | ---------------- |
| DT    | `max_depth=3, min_samples_leaf=60` | **0,517 ± 0,034** | 0,473 | 169,4 |
| RF    | `max_depth=3, min_samples_leaf=40, n_estimators=300` | **0,517 ± 0,034** | 0,475 | 169,1 |
| **Naive (Hectares)** | – | 0,501 ± 0,030 | 0,461 | 171,4 |
| KNN   | `n_neighbors=40, weights=uniform` | 0,490 ± 0,029 | 0,463 | 170,2 |
| SVR   | `C=0.1, epsilon=0.5, gamma=0.1` | 0,489 ± 0,021 | 0,454 | 174,1 |
| Ridge | `alpha=0.01` (LR default sama) | 0,357 ± 0,022 | 0,371 | 187,9 |

- DT/RF/KNN/SVR tuned **setara** `Naive (Hectares)` (selisih < 1 std). DT/RF ≥ Naive di 14/15 fold, tapi MAE-nya hanya ±3 kg/ha lebih kecil. LR/Ridge lebih buruk.

**5D: permutation importance per kelompok fitur (DT tuned, test 80:20)**

- Luas lahan (`Hectares` + 10 fitur proporsional) ΔR² 0,93 (MAE +125 kg/ha). `Trash` 0,05. Lokasi/cuaca, varietas, tanah, dan persemaian ≈ 0 di semua model.
- `Trash`/ha = kode varietas. Tanpa `Trash`, DT/RF tetap 0,516 (setara), jadi `Trash` tidak membawa informasi baru.

## Kesimpulan Sementara

1. R² 0,99 di paper acuan hampir seluruhnya dijelaskan oleh luas lahan (`Hectares`).
2. Kelemahan paper yang kami tunjukkan: tanpa baseline naif, duplikat tidak dihapus, SVR gagal karena target tidak di-scale, dan evaluasi hanya satu split.
3. Dengan evaluasi yang robust, KNN/DT/RF/SVR **setara**, dan klaim "LR terbaik" tidak didukung.
4. 5 fitur esensial sudah cukup; 39 fitur lainnya redundan.
5. Untuk produktivitas (kg/ha), faktor dominan tetap kategori luas lahan. Dataset ini tidak memuat informasi yang cukup untuk menjelaskan sisa variasinya.
6. Tuning (Sk 3 & Sk 5C) hanya mengangkat model sampai **setara** `Naive (Hectares)` (selisih < 1 std).

## Struktur Repo

```
FP-MachineLearning/
├── Dataset/Paddy/paddydataset.csv     ← dataset utama
├── EDA and Preprocessing/notebook.ipynb
├── Modeling/
│   ├── 01_baseline_paper.ipynb        ← Sk 1A & 1B
│   ├── 02_split_and_cv.ipynb          ← Sk 2
│   ├── 03_tuning.ipynb                ← Sk 3
│   ├── 04_feature_selection.ipynb     ← Sk 4
│   └── 05_yield_per_ha.ipynb          ← Sk 5
├── Results/
│   ├── results_sk{n}.csv              ← 1 file per skenario, skema kolom sama
│   ├── sk3_best_params.json
│   └── figures/sk{n}_*.png
├── Roadmap/roadmap.md                 ← guidebook & konvensi tim (baca dulu!)
└── Paper/                             ← paper acuan & pendukung
```

Menggabungkan semua hasil:

```python
import pandas as pd
from pathlib import Path

results = pd.concat(
    [pd.read_csv(f, dtype={'scenario': str}) for f in sorted(Path('Results').glob('results_sk*.csv'))],
    ignore_index=True,
)
```

## Cara Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Jalankan notebook di `Modeling/` sesuai urutan nomor. Konvensi wajib (random_state, CV di-shuffle, KNN `kd_tree`, skema CSV) ada di [`Roadmap/roadmap.md`](Roadmap/roadmap.md).

## Referensi

1. Sitohang dkk., _Comparative Analysis of Machine Learning Regression Models for Paddy Yield Prediction_, BIMA. doi: [10.65780/bima.v1i3.17](https://doi.org/10.65780/bima.v1i3.17)
2. Yohandoko & Supriyanto (2023), _Panel Data Analysis on Rice (Paddy) Production in Indonesia 2018–2021_, IJMSC. doi: [10.46336/ijmsc.v1i3.27](https://doi.org/10.46336/ijmsc.v1i3.27)
3. UCI Machine Learning Repository, _Paddy Dataset_: https://archive.ics.uci.edu/dataset/1186/paddy+dataset
