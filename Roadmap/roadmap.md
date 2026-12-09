# 🌾 FP Machine Learning — Guidebook & Roadmap Tim (Group 10)

> Dokumen acuan tunggal untuk semua anggota & agen AI yang membantu proyek ini.
> Baca sampai habis sebelum mengerjakan bagian mana pun. Kalau ada yang bertentangan
> dengan dokumen ini, tanya dulu di grup — jangan diputuskan sendiri.
>
> **Versi: 2 Des 2026 (final).** Semua angka acuan di §4 dan §7 sudah dihitung ulang dengan konvensi final
> (dedup, CV di-shuffle, KNN `kd_tree`, target scaling, definisi baku `Naive (Hectares)`).
> Perubahan utama dari versi proposal:
> - 1 CSV per skenario + skema kolom baku (§2, §6 "Definisi baku")
> - ⚠️ data terurut per Hectares → CV **wajib shuffle**, `cv=5` dilarang (§3.4, §6)
> - KNN `algorithm='kd_tree'` (§6); grid tuning diperluas + pengecualian batas alami (§7)
> - ⚠️ `Naive (Hectares)` = **rata-rata target per nilai Hectares** (one-hot), untuk SEMUA skenario (§6)
> - Pertanyaan terbuka soal `Trash` (§3.4 poin 7); git workflow (§10)

---

## 0. TL;DR

- **Tugas:** regresi — memprediksi `Paddy yield(in Kg)` dari data lahan, pupuk, dan cuaca.
- **Dataset:** UCI Paddy Dataset (Tamil Nadu, India), 2.789 baris × 45 kolom, tanpa missing value, **451 duplikat**.
- **Paper acuan:** Sitohang dkk. (2026), _Comparative Analysis of ML Regression Models for Paddy Yield Prediction_ (BIMA, doi 10.65780/bima.v1i3.17). Hasil: LR terbaik, R² 0,9896.
- **Inovasi kita:** paper acuan _tidak salah hitung_, tapi R² 0,99-nya **hampir seluruhnya berasal dari `Hectares`**. Kita membuktikan itu, memperbaiki kelemahan metodologinya (duplikat, SVR, single split), lalu menjawab pertanyaan yang lebih bermakna: **"faktor apa yang menentukan produktivitas (yield per hektar)?"**

---

## 1. Konteks Proyek

| Item            | Isi                                                                                                                                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mata kuliah     | Pembelajaran Mesin (Machine Learning), ITS — Final Project                                                                                                                                                            |
| Judul           | Prediksi Hasil Panen Padi: Pendekatan Regresi Machine Learning                                                                                                                                                        |
| Anggota         | Maria Putu Evelyne Corena Puryatma (5054251011), Rafa Rizki Aira Swala (5054251017), Dinnetza Araafya Yudetti (5054251018), A. Toriq Azhar (5054251047), Kadek Nathania Gavrila Astika (5054251050)                   |
| Latar belakang  | Padi = makanan pokok Indonesia → prediksi panen membantu perencanaan produksi & kebijakan pangan                                                                                                                      |
| Paper pendukung | Yohandoko & Supriyanto (2023), _Panel Data Analysis on Rice Production in Indonesia 2018–2021_ (IJMSC) — konteks kebijakan Indonesia (pupuk subsidi, irigasi), **bukan** metode ML. Pakai hanya untuk latar belakang. |
| Status          | ✅ Proposal · ✅ EDA · ✅ Skenario 3 (Toriq, merged; perlu run ulang dengan grid baru) · ✅ Skenario 5–6 (Elyne, merged; perbaikan minor menyusul) · ⏳ Skenario 1 (Aira) · ⏳ Skenario 2 (Gabby) · ✅ Skenario 4 (Arfy, merged) · ⏳ Laporan/PPT akhir |

> ⚠️ Dataset berasal dari **India**, bukan Indonesia. Di laporan, tulis "relevan untuk konteks ketahanan pangan Indonesia", jangan klaim datanya dari Indonesia.

---

## 2. Struktur Repo

```
FP-MachineLearning/
├── README.md                         ← proposal versi teks
├── Dataset/
│   ├── Paddy/paddydataset.csv        ← ✅ DATASET KITA
│   └── Students-Dropout-.../data.csv ← ❌ sisa, ABAIKAN (bukan dataset FP)
├── EDA and Preprocessing/
│   ├── notebook.ipynb                ← EDA (cell 0–19)
│   ├── notes.md                      ← kosong
│   └── target_distribution.png       ← dipakai di PPT
├── Paper/
│   ├── Comparative_Analysis_...pdf   ← paper acuan utama
│   ├── 16.+IJMSC...pdf               ← paper konteks Indonesia
│   └── FP ML SEM 3_Paddy.pdf         ← PPT proposal (Canva, 12 slide)
├── Roadmap/
│   └── roadmap.md                    ← dokumen ini
├── Modeling/
│   ├── 01_baseline_paper.ipynb       ← Sk 1 (Aira)      ✅
│   ├── 02_split_and_cv.ipynb         ← Sk 2 (Gabby)     ⏳
│   ├── 03_tuning.ipynb               ← Sk 3 (Toriq)     ✅
│   ├── 04_feature_selection.ipynb    ← Sk 4 (Arfy)      ✅
│   └── 05_yield_per_ha.ipynb         ← Sk 5–6 (Elyne)   ✅
└── Results/
    ├── results_sk1.csv … results_sk5_6.csv   ← 1 file per skenario, kolom sama (RESULT_COLS)
    ├── sk3_best_params.json                  ← best params Skenario 3
    └── figures/                              ← nama file: sk{n}_*.png (figur lama s5_*/s6_* akan di-rename ke sk5_*/sk6_*)
```

> **Kenapa 1 CSV per skenario?** Kalau semua menulis ke satu file, pasti conflict saat merge PR.
> Di tahap integrasi, semua file digabung:
> `pd.concat([pd.read_csv(f, dtype={'scenario': str}) for f in sorted(Path('Results').glob('results_sk*.csv'))], ignore_index=True)`
> (`dtype={'scenario': str}` wajib, supaya `'1A'`/`'1B'` dan `5`/`6` bertipe sama setelah digabung.)

---

## 3. Dataset — Fakta yang Sudah Terverifikasi

### 3.1 Ringkasan

- 2.789 baris, 45 kolom (44 fitur + 1 target). Tipe: **19 int64, 18 float64, 8 kategorikal**.
- Missing value: **0**. Duplikat: **451** baris (sisa 2.338 setelah `drop_duplicates()`).
- Kategorikal: `Agriblock` (6), `Variety` (3), `Soil Types` (2), `Nursery` (2), `Wind Direction_D1_D30 … D91_D120` (4 kolom).

### 3.2 Pengelompokan atribut (sesuai PPT proposal)

| Kelompok                     | Contoh                                                                                          | Jumlah |
| ---------------------------- | ----------------------------------------------------------------------------------------------- | ------ |
| Lahan & tanaman              | Hectares, Agriblock, Variety, Soil Types                                                        | 4      |
| Pembibitan & persiapan lahan | Seedrate, Nursery, Nursery area, LP_Mainfield, LP_nurseryarea                                   | 5      |
| Pemupukan & perawatan        | DAP_20days, Urea_40Days, Potassh_50Days, Micronutrients_70Days, Weed28D_thiobencarb, Pest_60Day | 6      |
| Pengairan                    | 30DRain, 30DAI, 30_50DRain, … (curah hujan & irigasi per fase)                                  | 8      |
| Temperatur                   | Min/Max temp D1–D120                                                                            | 8      |
| Angin                        | Kecepatan & arah angin per fase                                                                 | 8      |
| Kelembapan                   | Relative Humidity per fase                                                                      | 4      |
| Sisa tanaman                 | Trash (in bundles)                                                                              | 1      |
| **Target**                   | **Paddy yield (in Kg)**                                                                         | 1      |

### 3.3 Statistik target

| Statistik           | Nilai                            |
| ------------------- | -------------------------------- |
| Min – Max           | 5.410 – 38.814 kg (range 33.404) |
| Mean / Median       | 22.518 / 24.636 kg               |
| Std (CV)            | 9.200 kg (≈ 41%)                 |
| Q1 – Q3             | 16.389 – 31.035 kg               |
| Skewness / Kurtosis | −0,32 / −1,07                    |

- Distribusi **multimodal (6 puncak)**, satu puncak per nilai `Hectares` (1–6 ha).
- Tidak ada outlier (IQR), jadi **tidak perlu** log-transform atau outlier handling.

### 3.4 ⚠️ Temuan struktural PENTING (wajib dipahami semua agen)

1. **`Hectares` mendominasi target.** Korelasi 0,995. Yield per hektar stabil: 5.410–6.469 kg/ha (data asli: mean 5.990, std 283; **setelah dedup: mean 5.985, std 289** — angka setelah dedup yang dipakai di Sk 5–6).
2. **10 fitur input = Hectares × konstanta.** Seedrate, LP_Mainfield, Nursery area, LP_nurseryarea, DAP, Weed, Urea, Potash, Micronutrients, Pest: dosis per hektar-nya **hanya 1 nilai unik** (korelasi 1,000 dengan Hectares). Fitur-fitur ini **tidak membawa informasi baru**.
3. **Cuaca = label Agriblock.** 28 kolom cuaca hanya punya **6 profil unik**, tepat satu per Agriblock. Model tidak bisa membedakan efek cuaca dari efek lokasi.
4. **Duplikat bocor ke test.** Pada split 80:20 tanpa dedup, **150 dari 558 baris test (27%) identik dengan baris di train**, sehingga skor terlalu optimis.
   - ⚠️ **Cara menghitungnya: kunci = SELURUH baris (fitur + target), bukan fitur saja.** Dataset hanya punya **411 vektor fitur unik** untuk 2.338 baris unik (lihat poin 2 & 3), jadi kunci fitur-saja akan menuduh ~54% baris test 1B "bocor" padahal targetnya berbeda. Dengan kunci baris penuh: 1A = 150/558, 1B = **0/468** ✔. Angka 150 bergantung `random_state` (dipakai 42); jangan jadikan invarian lintas seed.
5. **Gotcha teknis:** nama kolom `'Hectares '` punya **spasi di belakang**. Selalu jalankan `data.columns = data.columns.str.strip()` di awal.
6. **⚠️ Data TERURUT berdasarkan `Hectares` (6 ha → 1 ha).** `cross_validate(..., cv=5)` / `cross_val_score(..., cv=5)` tanpa shuffle memakai `KFold` **tanpa acak**, sehingga tiap fold berisi ukuran lahan yang berbeda dari data train-nya. Bukti (RF, target kg): `cv=5` → R² per fold **−0,37 / 0,71 / −0,19 / −4,96 / −0,78**; `KFold(5, shuffle=True, random_state=42)` → **0,99** di semua fold. **Jangan pernah pakai `cv=5` (angka) — selalu objek CV yang di-shuffle.** `train_test_split` dan `RepeatedKFold` sudah otomatis mengacak.
7. **❓ Pertanyaan terbuka — `Trash (in bundles)`.** Trash per hektar hanya punya 3 nilai (80/90/100 bundle/ha), jadi Trash ≈ Hectares × konstanta. Kalau Trash (jerami/sisa tanaman) **diukur setelah panen**, secara metodologi ia **tidak boleh** jadi input prediksi (informasinya belum tersedia saat prediksi dibuat). Cek awal: membuang Trash **tidak mengubah skor** (yield/ha RF 0,405 → 0,406; target kg tetap 0,990), jadi dampak praktisnya kecil. **Keputusan tim (belum diambil):** (a) tetap dipakai untuk konsistensi dengan Sk 3 & 5 yang sudah jalan + tulis di limitasi, atau (b) dibuang di semua skenario. Sampai diputuskan, **jangan ubah fitur**, tapi tiap PJ boleh menambah 1 baris uji "tanpa Trash" sebagai pembanding.

---

## 4. Paper Acuan — Ringkasan & Kelemahan

**Setup paper:** cleaning → StandardScaler (fitur) → split acak 80:20 → LR, KNN, DT, RF, SVR (default) → R², RMSE.

| Model             | R² (paper)  | RMSE (paper) |
| ----------------- | ----------- | ------------ |
| Linear Regression | 0,9896      | 942,09       |
| KNN               | 0,9885      | 991,85       |
| Decision Tree     | 0,9888      | 979,70       |
| Random Forest     | 0,9890      | 968,79       |
| SVR               | **−0,0121** | 9.308,56     |

**Kelemahan (= celah inovasi kita):**
| # | Kelemahan paper | Bukti dari cek kita |
|---|---|---|
| K1 | Tidak ada **baseline naif** | Di setup paper (split 80:20, dengan duplikat): `LinearRegression` dengan **Hectares saja** → R² **0,9889**. Lebih ekstrem lagi: **rata-rata yield per nilai Hectares** (`Naive (Hectares)` baku, §6) → R² **0,9911**, **lebih tinggi dari semua model di paper** (LR 0,9896). |
| K2 | **Duplikat tidak dihapus** sebelum split | 27% baris test identik dengan train. Setelah dedup, semua skor turun (LR 0,9894 → 0,9878). |
| K3 | **SVR gagal karena target tidak di-scale** (bukan "butuh tuning ekstensif") | Replikasi kita tanpa scaling target: SVR R² −0,0097 (sama dengan paper). Dengan `TransformedTargetRegressor(StandardScaler)`: **R² 0,9904**, setara model terbaik. |
| K4 | **Single split**, tanpa CV / std | Repeated 5-fold CV (×3): LR 0,9890 ± 0,0013, RF 0,9902 ± 0,0010, SVR 0,9903 ± 0,0011. **Selisih antar model < 1 std**, jadi klaim "LR terbaik" tidak didukung statistik. |
| K5 | Tidak membahas **redundansi fitur** | Lihat §3.4 poin 2–3. |
| K6 | Klaim preprocessing tidak sesuai data | Paper menyebut imputasi missing value & penanganan outlier, padahal datanya tidak punya keduanya. |
| K7 | Hanya melaporkan R² & RMSE di tabel hasil | MAE & MSE disebut di metode tapi tidak dilaporkan. |
| K8 | Limitasi "dataset region-specific" disebut, tapi tidak diuji | Bisa diuji parsial dengan **Leave-One-Agriblock-Out**. |

---

## 5. Inovasi Kita (Kontribusi Proyek)

1. **Replikasi + audit** setup paper (Skenario 1), lalu tunjukkan bahwa R² 0,99 ≈ efek `Hectares` (baseline naif).
2. **Pipeline yang bersih dari leakage:** dedup sebelum split, scaler di dalam `Pipeline`, target scaling untuk SVR.
3. **Evaluasi yang robust:** repeated K-fold CV dengan mean ± std, bukan satu split.
4. **Seleksi fitur berbasis EDA:** 44 fitur → ~5 fitur esensial tanpa kehilangan akurasi (cek awal: RF R² 0,9902 dengan `Hectares, Agriblock, Variety, Soil Types, Nursery`, setara semua fitur 0,9902).
5. **⭐ Target produktivitas: yield per hektar (kg/ha).** Pertanyaan yang lebih bermakna untuk petani: _"di luar luas lahan, apa yang membuat panen per hektar lebih tinggi?"_ Hasil Sk 5: R² model default hanya **0,36–0,46**, dan **baseline rata-rata per luas lahan (`Naive (Hectares)`, R² 0,49) mengalahkan semua model default**. Setelah tuning, model terbaik hanya sedikit di atas baseline. Batas atas R² dengan fitur yang tersedia ≈ 0,59.
6. **Uji generalisasi lokasi:** Leave-One-Agriblock-Out pada target yield/ha (cek awal: RF 0,48, LR 0,36, SVR 0,34).

> Narasi untuk presentasi (diperbarui setelah hasil Sk 3 & 5–6):
> _"Paper acuan melaporkan R² 0,99, tapi angka itu hampir seluruhnya dijelaskan oleh luas lahan. Setelah metodologinya kami perbaiki dan targetnya kami ganti menjadi **produktivitas per hektar**, faktor dominan tetap kategori luas lahan. Lokasi/cuaca, varietas, jenis tanah, dan persemaian hampir tidak menambah informasi pada dataset ini. Ini batasan data, bukan kegagalan model."_

---

## 6. Alur Kerja Final (Pipeline)

```
Load CSV → strip nama kolom
  → EDA (sudah)
  → Cleaning: drop_duplicates()            ← SEBELUM split
  → Tentukan target: kg (utama) / kg per ha (inovasi)
  → Split / CV (random_state = 42)
  → Pipeline:
       ColumnTransformer(
         StandardScaler   → numerik
         OneHotEncoder    → kategorikal (handle_unknown='ignore')
       )
       → Model  (dibungkus TransformedTargetRegressor(StandardScaler) untuk SVR, boleh untuk semua)
  → Training (LR, KNN, DT, RF, SVR)
  → Hyperparameter tuning (GridSearchCV, hanya di data train / CV)
  → Evaluasi (MAE, MSE, RMSE, R²) + baseline naif
  → Perbandingan → pemilihan model terbaik → kesimpulan
```

### Aturan wajib (do / don't)

| ✅ DO                                                                     | ❌ DON'T                                                       |
| ------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `random_state=42` di semua split, CV, dan model                           | Fit scaler/encoder di **seluruh** data sebelum split (leakage) |
| `drop_duplicates()` sebelum split (kecuali Skenario 1A yang meniru paper) | Melakukan tuning dengan melihat skor test set                  |
| Semua preprocessing di dalam `Pipeline`                                   | Membuang target outlier (tidak ada outlier)                    |
| Selalu laporkan **baseline naif** di samping model                        | Log-transform target (skew −0,32 tidak perlu)                  |
| Laporkan CV sebagai **mean ± std**                                        | Klaim "model X terbaik" kalau selisihnya < 1 std               |
| CV pakai objek yang di-shuffle: `KFold(5, shuffle=True, random_state=42)` / `RepeatedKFold(5, 3, random_state=42)` | `cv=5` (angka) — data terurut per Hectares, fold jadi tidak acak (§3.4 poin 6) |
| Kolom kategorikal: `select_dtypes(exclude='number')` | `select_dtypes('object')` — deprecated di pandas 3, kolom string bisa tidak terdeteksi |
| KNN: `KNeighborsRegressor(algorithm='kd_tree')` supaya hasil sama di semua laptop | KNN default (`algorithm='auto'`/brute) — banyak tie jarak, urutan tetangga bisa beda antar mesin |
| Simpan angka ke `Results/results_sk{n}.csv` milik skenario sendiri        | Menulis ke CSV / notebook skenario orang lain                  |
| Bandingkan model terbaik dengan `Naive (Hectares)`, bukan hanya antar model | Menyebut "model X terbaik" kalau tidak mengalahkan baseline    |
| Kalau best param jatuh di ujung grid → perluas grid & run ulang (kecuali batas alami, lihat §7) | Menulis angka di laporan yang tidak ada di CSV                 |

### Template kode inti (pakai ini supaya semua notebook konsisten)

> **Template acuan yang sudah jadi:** `Modeling/03_tuning.ipynb` (target kg) atau `Modeling/05_yield_per_ha.ipynb` (target kg/ha).
> Salin cell setup, pipeline (`pre`, `build`), fungsi ringkasan CV, serta `RESULT_COLS` + `save_results`,
> lalu ganti nama file output ke `results_sk{n}.csv` milikmu. **Tidak perlu menunggu `utils.py`.**
> Kode di bawah adalah versi minimalnya.

```python
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split, RepeatedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

RS = 42
TARGET = 'Paddy yield(in Kg)'

data = pd.read_csv('Dataset/Paddy/paddydataset.csv')
data.columns = data.columns.str.strip()
data = data.drop_duplicates().reset_index(drop=True)

X = data.drop(columns=[TARGET]); y = data[TARGET]
cat_cols = X.select_dtypes(exclude='number').columns.tolist()   # aman untuk pandas 2 & 3 ('object' deprecated di pandas 3)
num_cols = [c for c in X.columns if c not in cat_cols]

pre = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
])

models = {
    'LR':  LinearRegression(),
    'KNN': KNeighborsRegressor(algorithm='kd_tree'),   # deterministik walau banyak tie jarak
    'DT':  DecisionTreeRegressor(random_state=RS),
    'RF':  RandomForestRegressor(random_state=RS, n_jobs=-1),
    'SVR': SVR(),
}

# Baseline baku (lihat "Definisi baku" di bawah): rata-rata target per nilai Hectares
naive_hectares = make_pipeline(
    ColumnTransformer([('ha', OneHotEncoder(handle_unknown='ignore'), ['Hectares'])]),
    LinearRegression())

def build(model):
    return TransformedTargetRegressor(make_pipeline(pre, model), transformer=StandardScaler())

cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=RS)
scoring = {'r2': 'r2', 'mae': 'neg_mean_absolute_error',
           'rmse': 'neg_root_mean_squared_error', 'mse': 'neg_mean_squared_error'}
rows = []
for name, est in {'Naive (Hectares)': naive_hectares, **{k: build(m) for k, m in models.items()}}.items():
    s = cross_validate(est, X, y, cv=cv, scoring=scoring)
    rows.append({'model': name,
                 'R2': s['test_r2'].mean(), 'R2_std': s['test_r2'].std(),
                 'MAE': -s['test_mae'].mean(), 'RMSE': -s['test_rmse'].mean()})
pd.DataFrame(rows).round(4)
```

### Definisi baku (WAJIB sama di semua notebook, supaya CSV bisa digabung)

**1. Baseline `Naive (Hectares)`** = rata-rata target **per nilai Hectares** (1–6 ha) = `OneHotEncoder(['Hectares'])` + `LinearRegression` (kode di template atas). Berlaku untuk target kg **dan** kg/ha.
- Kenapa bukan `LinearRegression` dengan Hectares numerik? Versi numerik **terlalu lemah** dan membuat model terlihat lebih bagus dari kenyataannya. Contoh Sk 3: model tuned vs baseline numerik selisih ±135 kg MAE (terlihat unggul jauh), tapi vs baseline per-ha selisihnya hanya ±7 kg MAE (setara).
- Versi numerik boleh ditampilkan **tambahan** di Sk 1 dengan nama `Naive (Hectares, linear)` untuk mereplikasi kritik K1, tapi perbandingan "model terbaik" selalu terhadap `Naive (Hectares)` baku.

**2. Skema CSV `Results/results_sk{n}.csv`**
```python
RESULT_COLS = ['scenario', 'setup', 'target', 'evaluation', 'model',
               'R2', 'R2_std', 'MAE', 'MAE_std', 'RMSE', 'RMSE_std', 'MSE', 'MSE_std',
               'n_train', 'n_test', 'notes']
```
| Kolom | Nilai yang dipakai |
| --- | --- |
| `scenario` | string: `'1A'`, `'1B'`, `'2'`, `'3'`, `'4a'`, `'4b'`, `'4c'`, `'5'`, `'6'` |
| `target` | `'Paddy yield (kg)'` atau `'yield_per_ha (kg/ha)'` (persis) |
| `setup` | `'<target> \| <fitur> \| <dup/dedup> \| <default/tuned>'`, contoh `'kg \| semua fitur \| dedup \| default'` |
| `evaluation` | `'Holdout 80:20'`, `'Holdout 70:30'`, `'RepeatedKFold 5x3'`, `'CV 5-fold (train 80:20)'`, `'RepeatedKFold 5x3 (train 80:20)'`, `'LOGO Agriblock (...)'` |
| `model` | `'Naive (Hectares)'`, `'LR'`, `'Ridge'`, `'KNN'`, `'DT'`, `'RF'`, `'SVR'` |
| `*_std` | `np.std` (ddof=0, default numpy/`cross_validate`); kosong untuk holdout tunggal |

**3. Nama figur:** `Results/figures/sk{n}_<deskripsi>.png` (contoh `sk2_cv_boxplot.png`, `sk5_permutation_importance.png`).

---

## 7. Skenario Eksperimen (Final)

Skenario 1–4 **sama seperti proposal**. Skenario 5–6 adalah **tambahan inovasi**.

| #        | Nama                  | Setup                                                                                                                                       | Tujuan                                                               | Output wajib                              |
| -------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ----------------------------------------- |
| **1A**   | Replikasi paper       | Split 80:20 (`random_state=42`), **dengan** duplikat, semua fitur, default, target tidak di-scale; + `Naive (Hectares)` & `Naive (Hectares, linear)` | Membuktikan kita bisa mereplikasi angka paper (termasuk SVR ≈ −0,01) | Tabel vs angka paper                      |
| **1B**   | Baseline bersih       | Sama dengan 1A tapi **dedup** + target scaling; + kedua baseline naif                                                                        | Mengukur efek leakage & bug SVR                                      | Tabel 1A vs 1B vs naif                    |
| **2**    | Proporsi split + CV   | Dedup, default, 5 model + `Naive (Hectares)`: holdout 80:20 vs 70:30 **+ `RepeatedKFold(5, 3)`** di seluruh data                            | Stabilitas model; mean ± std                                         | Tabel + boxplot R² per model              |
| **3**    | Hyperparameter tuning | `GridSearchCV(cv=KFold(5, shuffle=True, random_state=42))` di data train 80:20; test hanya untuk evaluasi akhir                              | Optimasi parameter                                                   | Best params + skor sebelum/sesudah        |
| **4**    | Seleksi fitur         | Dedup, default, `RepeatedKFold(5, 3)`: (a) semua fitur, (b) buang 10 fitur redundan (Trash tetap, sampai diputuskan), (c) compact: Hectares + Agriblock + Variety + Soil Types + Nursery | Apakah fitur esensial saja cukup                                     | Tabel (a)/(b)/(c)                         |
| **5** ⭐ | Target yield/ha       | Target = `yield / Hectares`, ulang Skenario 2–3                                                                                             | Prediksi **produktivitas**, perbandingan model jadi bermakna         | Tabel R²/MAE (kg/ha) + feature importance |
| **6** ⭐ | Generalisasi lokasi   | `LeaveOneGroupOut(groups=Agriblock)` pada target yield/ha                                                                                   | Uji limitasi "region-specific" paper                                 | R² per agriblock yang di-hold-out         |

### Grid tuning (Skenario 3 & 5) — diperluas

> Grid lama terlalu sempit: di Sk 3 dan Sk 5 beberapa best params jatuh di **ujung grid**
> (RF `max_depth=5`/`n_estimators=300`, DT `min_samples_leaf=20`, KNN `n_neighbors=15`,
> SVR `epsilon=0.01/0.2`, `gamma=0.01`). Artinya optimum bisa ada di luar grid. Pakai grid di bawah.

```python
param_grids = {
  'KNN': {'regressor__kneighborsregressor__n_neighbors': [5, 10, 15, 25, 40, 60],
          'regressor__kneighborsregressor__weights': ['uniform', 'distance']},
  'DT':  {'regressor__decisiontreeregressor__max_depth': [2, 3, 4, 5, 8, None],
          'regressor__decisiontreeregressor__min_samples_leaf': [1, 5, 10, 20, 40]},
  'RF':  {'regressor__randomforestregressor__n_estimators': [100, 300, 500],
          'regressor__randomforestregressor__max_depth': [2, 3, 4, 5, 10, None],
          'regressor__randomforestregressor__min_samples_leaf': [1, 5, 10]},
  'SVR': {'regressor__svr__C': [0.1, 1, 10, 100],
          'regressor__svr__gamma': ['scale', 0.001, 0.01, 0.1],
          'regressor__svr__epsilon': [0.001, 0.01, 0.1, 0.2, 0.5, 1.0]},
}
# LR tidak punya hyperparameter → Ridge(alpha) sebagai pembanding (opsional)
# Aturan: kalau best param MASIH di ujung grid, perluas ke arah itu lalu run ulang.
# PENGECUALIAN (batas alami, TIDAK perlu diperluas):
#   - min_samples_leaf = 1     -> tidak bisa lebih kecil
#   - max_depth = None         -> sudah tanpa batas
#   - n_estimators (berapa pun)-> pohon lebih banyak tidak memperburuk, hanya lebih lambat
#   - weights ('uniform'/'distance'), gamma='scale' -> kategori, bukan rentang
# Kalau optimum masih di ujung setelah 1x perluasan, cukup catat di laporan, jangan perluas tanpa akhir.
```

**Catatan per skenario:**
- **Sk 3 (✅):** sudah jalan dengan grid lama → **run ulang dengan grid di atas**.
- **Sk 5:** tuning dilakukan **sendiri** di target kg/ha. Best params Sk 3 (target kg, `Results/sk3_best_params.json`) hanya pembanding, tidak dipakai langsung karena targetnya beda.
- **Sk 5 (tambahan):** varian `Hectares` di-one-hot. Efek luas lahan ke yield/ha **tidak linear** (1–3 ha ≈ 5.740, 4 ha ≈ 6.109, 5 ha ≈ 6.203, 6 ha ≈ 6.043 kg/ha), jadi LR/SVR dengan Hectares numerik tidak bisa menangkapnya (cek awal: LR 0,360 → 0,502 dengan Hectares one-hot).

> Prefix `regressor__` muncul karena model dibungkus `TransformedTargetRegressor`. Cek nama persisnya dengan `build(m).get_params().keys()`.

### Angka acuan (WAJIB direplikasi; dihitung dengan konvensi final)

R² (dan MAE untuk baris tertentu). `Naive (Hectares)` = baku (rata-rata per ha); `Naive linear` = LR dengan Hectares numerik.

| Setup | LR | KNN (kd_tree) | DT | RF | SVR | Naive (Hectares) | Naive linear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1A: dengan duplikat, split 80:20, target tidak di-scale | 0,9894 | 0,9909 | 0,9899 | 0,9903 | **−0,0097** | **0,9911** | 0,9889 |
| 1A + target scaling (bukti K3) | 0,9894 | 0,9909 | 0,9899 | 0,9903 | 0,9904 | 0,9911 | 0,9889 |
| 1B: dedup, split 80:20, target di-scale | 0,9878 | 0,9888 | 0,9888 | 0,9890 | 0,9888 | **0,9895** | 0,9875 |
| 1B: MAE (kg) | 768 | 701 | 702 | 696 | 764 | 672 | 763 |
| 2: dedup, RepeatedKFold 5×3 | 0,9890 ± 0,0013 | 0,9900 ± 0,0013 | 0,9899 ± 0,0011 | 0,9902 ± 0,0010 | 0,9903 ± 0,0011 | **0,9909 ± 0,0012** | 0,9886 ± 0,0014 |
| 5: yield/ha, RepeatedKFold 5×3 | 0,360 ± 0,038 | 0,406 ± 0,045 | 0,380 ± 0,041 | 0,405 ± 0,039 | 0,459 ± 0,035 | **0,493 ± 0,033** | – |
| 6: yield/ha, LOGO-Agriblock | 0,358 | 0,383 | 0,413 | 0,482 | 0,337 | 0,487 | – |

> Catatan: KNN 1A = 0,9909 dengan `kd_tree` (0,9904 dengan algoritma default) → bukti kenapa `kd_tree` diwajibkan.
> **Temuan penting:** pada model **default**, `Naive (Hectares)` ≥ semua model, baik target kg maupun kg/ha.

### Hasil yang sudah ada (dari notebook yang sudah di-merge)

| Skenario | Temuan utama |
| -------- | ------------ |
| **3** (kg, tuned, RepeatedKFold 5×3 di train) | RF 0,9918 ± 0,0009 ≈ DT 0,9917 ≈ SVR 0,9913 ≈ KNN 0,9911 → **setara** (< 1 std). LR/Ridge 0,9893. Notebook saat ini memakai baseline **linear** (0,9890, MAE 737) sehingga model tuned tampak unggul ±135 kg. Terhadap `Naive (Hectares)` baku (0,9913 ± 0,0008, MAE 609) model tuned **setara** (selisih 0,0005 < 1 std, ±7 kg MAE). Test 80:20: RF tuned 0,9903 vs baseline baku 0,9895. → perlu diperbarui saat run ulang. Klaim paper "LR terbaik" tidak didukung (LR/Ridge justru terendah). |
| **5A** (kg/ha, default, RepeatedKFold 5×3) | **Naive (Hectares) 0,493 > semua model**: SVR 0,459, KNN 0,406, RF 0,405, DT 0,380, LR 0,360. Batas atas R² dengan fitur yang ada ≈ 0,59 (in-sample). |
| **5C** (kg/ha, tuned, test 80:20) | RF 0,487, DT 0,475 → hanya sedikit di atas Naive (Hectares) 0,461. |
| **5D** (permutation importance per kelompok) | Luas lahan ≈ 0,93; Trash ≈ 0,04; lokasi/cuaca, varietas, tanah, persemaian ≈ 0. |
| **6** (kg/ha, LOGO-Agriblock) | RF 0,482 ≈ Naive (Hectares) 0,487 → lokasi/cuaca hampir tidak berpengaruh, model tetap stabil di lokasi baru. |
| **1A / 1B** (replikasi paper, holdout 80:20) | **1A** (`dup`, target mentah): LR 0,9894 / KNN 0,9908 / DT 0,9899 / RF 0,9903 → cocok paper (±0,002), tetapi **SVR R² = −0,0097 (MAE 7.477 kg)** ≈ paper (−0,0121) ⇒ bug SVR tanpa target scaling berhasil direplikasi. **1A + target scaling**: SVR 0,9904 (MAE 686 kg, ΔR² +1,0001), model lain berubah ≤ 0,000007. **1B** (`dedup` + scaling, 1.870/468): semua model 0,9875–0,9890, Naive (Hectares) 0,9895 tetap tertinggi (5/5 model ≤ baseline) ⇒ **tidak ada model yang mengalahkan baseline naif**. Kebocoran duplikat: 1A 150/558 (26,9%) → 1B **0/468**. |

---

## 8. Metrik Evaluasi

| Metrik | Satuan                     | Fungsi di laporan                           |
| ------ | -------------------------- | ------------------------------------------- |
| MAE    | kg (atau kg/ha di Sk. 5–6) | Error rata-rata, mudah dijelaskan ke petani |
| MSE    | kg² (kg²/ha² di Sk. 5–6)   | Dilaporkan untuk kelengkapan                |
| RMSE   | kg (kg/ha di Sk. 5–6)      | Menghukum error besar                       |
| R²     | –                          | Proporsi variasi yang dijelaskan            |

- **Pemilihan model terbaik:** MAE terendah + R² tertinggi (sesuai proposal), **dengan syarat** selisihnya > 1 std CV. Kalau tidak, pilih model paling sederhana/interpretable dan tulis bahwa performanya setara.
- Selalu tampilkan **baseline naif** di tabel yang sama.
- ⚠️ Koreksi PPT proposal: MSE **bukan** loss function semua model. RF/DT memakai squared error sebagai kriteria split, SVR memakai ε-insensitive loss, KNN tidak punya loss. Di laporan, tulis "MSE mengukur rata-rata kuadrat error".

---

## 9. Visualisasi Wajib untuk Laporan/PPT

1. Distribusi target (histogram + KDE + boxplot) — ✅ sudah (`target_distribution.png`)
2. Hectares vs Yield (scatter + boxplot) — ✅ sudah (cell 15)
3. Histogram yield per hektar — ✅ sudah (cell 16)
4. Bar chart R² semua model + garis baseline naif (Skenario 1A/1B)
5. Boxplot R² dari CV per model (Skenario 2) — sudah ada versi Sk 3 & Sk 5
6. Actual vs Predicted + residual plot model terbaik (seperti Fig. 1 & 3 paper) — ✅ Sk 3; ⏳ Sk 5
7. Tabel/bar perbandingan jumlah fitur vs R² (Skenario 4)
8. Feature importance (permutation importance di **test/CV**, bukan train) untuk target yield/ha (Skenario 5) — ✅ (pakai panel **per kelompok**)
9. R² per agriblock yang di-hold-out (Skenario 6) — ✅

---

## 10. Pembagian Tugas (Final)

| Anggota                               | Skenario | Tugas                                                                                                                                              | Output                              |
| ------------------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| Aira (Rafa Rizki Aira Swala)          | 1A & 1B ✅ | Replikasi paper, baseline bersih (dedup + target scaling + baseline naif); opsional: pindahkan template ke `Modeling/utils.py`               | `01_baseline_paper.ipynb` ✅        |
| Gabby (Kadek Nathania Gavrila Astika) | 2        | Split 80:20 vs 70:30 + Repeated 5-fold CV (mean ± std), boxplot R²                                                                                 | `02_split_and_cv.ipynb`             |
| Toriq (A. Toriq Azhar)                | 3        | GridSearchCV untuk KNN, DT, RF, SVR (+ Ridge opsional), skor before/after                                                                          | `03_tuning.ipynb`                   |
| Arfy (Dinnetza Araafya Yudetti)       | 4 ✅      | Seleksi fitur: (a) semua, (b) tanpa 10 fitur redundan, (c) compact 5 fitur                                                                         | `04_feature_selection.ipynb` ✅     |
| Elyne (Maria Putu Evelyne C. P.)      | 5 & 6 ⭐ | Target yield/ha: CV + tuning + permutation importance; Leave-One-Agriblock-Out                                                                     | `05_yield_per_ha.ipynb`             |
| Semua                                 | –        | Isi `Results/results_sk{n}.csv` masing-masing, figur, laporan & PPT akhir                                                                          | –                                   |

### Urutan kerja (update 2 Des)

1. Template acuan = `Modeling/03_tuning.ipynb` (kg) / `05_yield_per_ha.ipynb` (kg/ha). **Tidak perlu menunggu `utils.py`.**
2. **Aira (Sk 1)** ✅ **selesai** → `01_baseline_paper.ipynb` + `Results/results_sk1.csv` (21 baris = 3 setup × 7 model) + 3 figur `sk1_*.png`; hasil di §7 (baris 1A/1B). **Gabby (Sk 2), Arfy (Sk 4)** lanjut paralel.
3. **Toriq** menjalankan ulang Sk 3: grid baru (§7), KNN `kd_tree`, `Naive (Hectares)` baku (one-hot), dan perbarui kesimpulan (§7 "Hasil" Sk 3). Perbaiki juga teks "Tersimpan: results_all.csv" → `results_sk3.csv`.
4. **Elyne** menerapkan perbaikan Sk 5: pembanding `Naive (Hectares)` di `compare_top`, grid baru, plot Actual vs Predicted + residual, varian Hectares one-hot, rename figur `s5_*`/`s6_*` → `sk5_*`/`sk6_*`, std LOGO pakai ddof=0, teks `results_all.csv` → `results_sk5_6.csv`.
5. Integrasi: gabungkan semua `Results/results_sk*.csv` (lihat §2), lalu tulis laporan.

### Git workflow

- Sebelum mulai kerja: `git checkout main && git pull`, lalu buat branch baru dari situ.
- Nama branch: `nama/skenario-n` (contoh: `aira/skenario-1`, `gabby/skenario-2`), lalu buka **Pull Request ke `main`**.
- `git pull` saat berada di branch sendiri **tidak** meng-update `main` → selalu cek `git branch --show-current`.
- Jangan edit notebook atau CSV milik skenario orang lain.
- Notebook harus lolos **Restart & Run All** sebelum PR.

## 11. Checklist Sebelum Submit

- [ ] Semua notebook jalan dari atas sampai bawah tanpa error (Restart & Run All)
- [ ] Path dataset relatif (`Dataset/Paddy/paddydataset.csv`), bukan path laptop pribadi
- [ ] `random_state=42` di mana-mana
- [ ] Tidak ada fit preprocessing di luar Pipeline
- [ ] Semua angka di laporan/PPT cocok dengan `Results/results_sk*.csv`
- [ ] `Naive (Hectares)` **baku** (rata-rata per ha, one-hot) ada di setiap tabel, dan model terbaik dibandingkan dengannya
- [ ] Kolom CSV mengikuti `RESULT_COLS` dan label baku (§6 "Definisi baku")
- [ ] Tidak ada best param di ujung grid (kecuali batas alami: `min_samples_leaf=1`, `max_depth=None`, `n_estimators`)
- [ ] Semua CV memakai objek yang di-shuffle (tidak ada `cv=5` berbentuk angka)
- [ ] KNN memakai `algorithm='kd_tree'`
- [ ] Keputusan soal `Trash` sudah diambil dan ditulis (§3.4 poin 7)
- [ ] Hasil skenario 1A dibandingkan dengan angka paper (dan selisihnya dijelaskan)
- [ ] Limitasi ditulis: dataset India, cuaca = proxy agriblock, fitur input proporsional terhadap luas lahan
- [ ] Revisi kecil PPT: tipe data (19 int, 18 float, 8 kategorikal), flowchart memuat 5 model (bukan 3), deskripsi MSE

---

## 12. Referensi

1. C. C. Sitohang, F. Kinkin, Budiman, "Comparative Analysis of Machine Learning Regression Models for Paddy Yield Prediction," _BIMA_, vol. 1, no. 3, 2026. doi:10.65780/bima.v1i3.17
2. S. Yohandoko, Supriyanto, "Panel Data Analysis on Rice (Paddy) Production in Indonesia 2018–2021," _IJMSC_, vol. 1, no. 3, pp. 44–53, 2023. doi:10.46336/ijmsc.v1i3.27
3. UCI ML Repository — Paddy Dataset: https://archive.ics.uci.edu/dataset/1186/paddy+dataset
