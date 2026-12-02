# 🌾 FP Machine Learning — Guidebook & Roadmap Tim (Group 10)

> Dokumen acuan tunggal untuk semua anggota & agen AI yang membantu proyek ini.
> Baca sampai habis sebelum mengerjakan bagian mana pun. Kalau ada yang bertentangan
> dengan dokumen ini, tanya dulu di grup — jangan diputuskan sendiri.
>
> **Isi roadmap:** konteks proyek, aturan kerja, definisi baku, pembagian tugas, dan alur kerja. Isinya dibuat stabil sampai akhir proyek.
> **Yang TIDAK ditulis di sini:** angka hasil skenario dan progres per orang. Hasil di-update masing-masing **di grup** (format di §10, Fase 2). Angka resmi = `Results/results_sk*.csv`.
>
> Versi: 2 Des 2026.

---

## 0. TL;DR

- **Tugas:** regresi — memprediksi `Paddy yield(in Kg)` dari data lahan, pupuk, dan cuaca.
- **Dataset:** UCI Paddy Dataset (Tamil Nadu, India), 2.789 baris × 45 kolom, tanpa missing value, **451 duplikat**.
- **Paper acuan:** Sitohang dkk. (2026), _Comparative Analysis of ML Regression Models for Paddy Yield Prediction_ (BIMA, doi 10.65780/bima.v1i3.17). Klaim paper: LR terbaik, R² ≈ 0,99.
- **Inovasi kita:** `Hectares` (luas lahan) berkorelasi 0,995 dengan target, jadi R² ≈ 0,99 di paper kemungkinan besar hanya mencerminkan luas lahan. Kita membuktikannya, memperbaiki kelemahan metodologi paper (tanpa baseline, duplikat, SVR, single split), lalu menjawab pertanyaan yang lebih bermakna: **"faktor apa yang menentukan produktivitas (yield per hektar)?"**

---

## 1. Konteks Proyek

| Item            | Isi                                                                                                                                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mata kuliah     | Pembelajaran Mesin (Machine Learning), ITS — Final Project                                                                                                                                                            |
| Judul           | Prediksi Hasil Panen Padi: Pendekatan Regresi Machine Learning                                                                                                                                                        |
| Anggota         | Maria Putu Evelyne Corena Puryatma (5054251011), Rafa Rizki Aira Swala (5054251017), Dinnetza Araafya Yudetti (5054251018), A. Toriq Azhar (5054251047), Kadek Nathania Gavrila Astika (5054251050)                   |
| Latar belakang  | Padi = makanan pokok Indonesia → prediksi panen membantu perencanaan produksi & kebijakan pangan                                                                                                                      |
| Paper pendukung | Yohandoko & Supriyanto (2023), _Panel Data Analysis on Rice Production in Indonesia 2018–2021_ (IJMSC) — konteks kebijakan Indonesia (pupuk subsidi, irigasi), **bukan** metode ML. Pakai hanya untuk latar belakang. |

> ⚠️ Dataset berasal dari **India**, bukan Indonesia. Di laporan, tulis "relevan untuk konteks ketahanan pangan Indonesia", jangan klaim datanya dari Indonesia.

---

## 2. Struktur Repo

```
FP-MachineLearning/
├── README.md                         ← proposal versi teks
├── .gitignore                        ← minimal berisi `.DS_Store`, `.ipynb_checkpoints/`, `__pycache__/`
├── Dataset/
│   └── Paddy/paddydataset.csv        ← satu-satunya dataset FP
├── EDA and Preprocessing/
│   ├── notebook.ipynb                ← EDA saja (preprocessing ada di notebook Modeling + Pipeline)
│   ├── notes.md
│   └── target_distribution.png       ← dipakai di PPT
├── Paper/
│   ├── Comparative_Analysis_...pdf   ← paper acuan utama
│   ├── 16.+IJMSC...pdf               ← paper konteks Indonesia
│   └── FP ML SEM 3_Paddy.pdf         ← PPT proposal (Canva, 12 slide)
├── Roadmap/
│   └── roadmap.md                    ← dokumen ini
├── Modeling/
│   ├── 01_baseline_paper.ipynb       ← Sk 1A & 1B (Aira)
│   ├── 02_split_and_cv.ipynb         ← Sk 2 (Gabby)
│   ├── 03_tuning.ipynb               ← Sk 3 (Toriq)
│   ├── 04_feature_selection.ipynb    ← Sk 4 (Arfy)
│   └── 05_yield_per_ha.ipynb         ← Sk 5 & 6 (Elyne)
└── Results/
    ├── results_sk1.csv … results_sk5_6.csv   ← 1 file per notebook, kolom sama (RESULT_COLS, §6)
    ├── sk3_best_params.json                  ← best params Skenario 3
    └── figures/                              ← sk{n}_<deskripsi>.png
```

> **Kenapa 1 CSV per notebook?** Kalau semua menulis ke satu file, pasti conflict saat merge PR.
> Di tahap integrasi (Fase 4, §10), semua file digabung:
> `pd.concat([pd.read_csv(f, dtype={'scenario': str}) for f in sorted(Path('Results').glob('results_sk*.csv'))], ignore_index=True)`
> (`dtype={'scenario': str}` wajib, supaya `'1A'`/`'1B'` dan `5`/`6` bertipe sama setelah digabung.)

---

## 3. Dataset — Fakta yang Memengaruhi Cara Kerja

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

### 3.3 Target

- Rentang 5.410 – 38.814 kg. Distribusi **multimodal (6 puncak)**, satu puncak per nilai `Hectares` (1–6 ha).
- Tidak ada outlier (IQR), skewness −0,32 → **tidak perlu** log-transform atau outlier handling.

### 3.4 ⚠️ Temuan struktural PENTING (wajib dipahami semua agen)

1. **`Hectares` mendominasi target.** Korelasi 0,995, sedangkan yield per hektar hanya bervariasi sempit (≈ 5.400–6.500 kg/ha). Ini alasan setiap tabel wajib memuat baseline `Naive (Hectares)` (§6), dan alasan target yield/ha di Sk 5–6.
2. **10 fitur input = Hectares × konstanta.** Seedrate, LP_Mainfield, Nursery area, LP_nurseryarea, DAP, Weed, Urea, Potash, Micronutrients, Pest: dosis per hektar-nya **hanya 1 nilai unik**. Fitur-fitur ini **tidak membawa informasi baru** → diuji di Sk 4.
3. **Cuaca = label Agriblock.** 28 kolom cuaca hanya punya **6 profil unik**, tepat satu per Agriblock. Efek cuaca tidak bisa dipisahkan dari efek lokasi → diuji di Sk 6 dan wajib ditulis di limitasi.
4. **Duplikat bocor ke test.** Pada split 80:20 tanpa dedup, ±27% baris test identik dengan baris di train, sehingga skor terlalu optimis. Karena itu `drop_duplicates()` **sebelum** split (kecuali Sk 1A yang sengaja meniru paper).
5. **Gotcha teknis:** nama kolom `'Hectares '` punya **spasi di belakang**. Selalu jalankan `data.columns = data.columns.str.strip()` di awal.
6. **⚠️ Data TERURUT berdasarkan `Hectares` (6 ha → 1 ha).** `cross_validate(..., cv=5)` / `cross_val_score(..., cv=5)` memakai `KFold` **tanpa acak**, sehingga tiap fold berisi ukuran lahan yang tidak ada di data train-nya dan skor CV jadi rusak (bisa negatif). **Jangan pernah pakai `cv=5` (angka) — selalu objek CV yang di-shuffle.** `train_test_split` dan `RepeatedKFold` sudah otomatis mengacak.
7. **❓ Pertanyaan terbuka — `Trash (in bundles)`.** Trash per hektar hanya punya 3 nilai (80/90/100 bundle/ha), jadi Trash ≈ Hectares × konstanta. Kalau Trash (jerami/sisa tanaman) **diukur setelah panen**, secara metodologi ia **tidak boleh** jadi input prediksi. Pilihan: (a) tetap dipakai + tulis di limitasi, atau (b) dibuang di semua skenario. Sampai diputuskan di grup, **jangan ubah fitur**; tiap PJ boleh menambah 1 baris uji "tanpa Trash" sebagai pembanding. Keputusan wajib diambil sebelum Fase 4 (§10).
8. **Banyak baris berfitur identik** (yield-nya beda, jadi tidak terhapus oleh dedup). Akibatnya KNN punya banyak tetangga dengan jarak **persis sama** (tie), dan tetangga mana yang terpilih bergantung pada detail numerik mesin. **Angka KNN bisa beda di desimal ke-4 antar laptop, bahkan dengan `kd_tree`.** Ini noise, bukan kesalahan (toleransi di §10, Fase 3).

---

## 4. Paper Acuan — Ringkasan & Celah yang Kita Uji

**Setup paper:** cleaning → StandardScaler (fitur) → split acak 80:20 → LR, KNN, DT, RF, SVR (default) → R², RMSE.

Angka yang dilaporkan paper (pembanding untuk Sk 1A):

| Model             | R² (paper)  | RMSE (paper) |
| ----------------- | ----------- | ------------ |
| Linear Regression | 0,9896      | 942,09       |
| KNN               | 0,9885      | 991,85       |
| Decision Tree     | 0,9888      | 979,70       |
| Random Forest     | 0,9890      | 968,79       |
| SVR               | −0,0121     | 9.308,56     |

**Kelemahan paper (= celah inovasi kita)** — buktinya ditulis di laporan, dari CSV hasil:

| #   | Kelemahan paper                                                                                          | Diuji / ditangani di                                                           |
| --- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| K1  | Tidak ada **baseline naif** (padahal `Hectares` saja sudah sangat prediktif, §3.4 poin 1)                | `Naive (Hectares)` di semua skenario (§6); Sk 1 membandingkannya dengan paper |
| K2  | **Duplikat tidak dihapus** sebelum split (§3.4 poin 4)                                                   | Sk 1A (dengan duplikat) vs 1B (dedup)                                          |
| K3  | SVR gagal dan disimpulkan "butuh tuning ekstensif"; dugaan kita penyebabnya **target tidak di-scale**   | Sk 1A dengan vs tanpa `TransformedTargetRegressor(StandardScaler)`             |
| K4  | **Single split**, tanpa CV / std, sehingga klaim "LR terbaik" tidak diuji stabilitasnya                  | Sk 2 (RepeatedKFold, mean ± std) + aturan "terbaik" (§8)                       |
| K5  | Tidak membahas **redundansi fitur** (§3.4 poin 2–3)                                                      | Sk 4                                                                           |
| K6  | Klaim preprocessing tidak sesuai data (imputasi missing value & outlier, padahal tidak ada)             | Laporan (fakta §3.1, §3.3)                                                     |
| K7  | Hanya melaporkan R² & RMSE (MAE & MSE disebut di metode tapi tidak dilaporkan)                           | Semua skenario melaporkan MAE, MSE, RMSE, R² (§8)                              |
| K8  | Limitasi "dataset region-specific" disebut, tapi tidak diuji                                             | Sk 6 (Leave-One-Agriblock-Out)                                                 |

---

## 5. Inovasi Kita (Kontribusi Proyek)

1. **Replikasi + audit** setup paper (Sk 1): apakah R² ≈ 0,99 juga dicapai baseline yang hanya tahu luas lahan?
2. **Pipeline yang bersih dari leakage:** dedup sebelum split, scaler di dalam `Pipeline`, target scaling untuk SVR.
3. **Evaluasi yang robust:** repeated K-fold CV dengan mean ± std, bukan satu split (Sk 2); tuning tanpa menyentuh test set (Sk 3).
4. **Seleksi fitur berbasis EDA** (Sk 4): apakah ~5 fitur esensial (`Hectares, Agriblock, Variety, Soil Types, Nursery`) cukup?
5. **⭐ Target produktivitas: yield per hektar (kg/ha)** (Sk 5): _"di luar luas lahan, apa yang membuat panen per hektar lebih tinggi?"_
6. **⭐ Uji generalisasi lokasi** (Sk 6): apakah model tetap akurat di Agriblock yang tidak pernah dilihat saat training?

> Narasi akhir untuk laporan/PPT disusun di Fase 5 (§10) dari angka di `Results/results_sk*.csv`, bukan dari dokumen ini.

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

| ✅ DO                                                                                                               | ❌ DON'T                                                                                    |
| ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `random_state=42` di semua split, CV, dan model                                                                     | Fit scaler/encoder di **seluruh** data sebelum split (leakage)                              |
| `drop_duplicates()` sebelum split (kecuali Skenario 1A yang meniru paper)                                           | Melakukan tuning dengan melihat skor test set                                               |
| Semua preprocessing di dalam `Pipeline`                                                                             | Membuang target outlier (tidak ada outlier)                                                 |
| Selalu laporkan **baseline naif** di samping model                                                                  | Log-transform target (skew −0,32 tidak perlu)                                               |
| Laporkan CV sebagai **mean ± std**                                                                                  | Klaim "model X terbaik" kalau selisihnya < 1 std                                            |
| CV pakai objek yang di-shuffle: `KFold(5, shuffle=True, random_state=42)` / `RepeatedKFold(5, 3, random_state=42)` | `cv=5` (angka) — data terurut per Hectares, fold jadi tidak acak (§3.4 poin 6)              |
| Kolom kategorikal: `select_dtypes(exclude='number')`                                                                | `select_dtypes('object')` — deprecated di pandas 3, kolom string bisa tidak terdeteksi      |
| KNN: `KNeighborsRegressor(algorithm='kd_tree')` supaya konfigurasi seragam di tim                                   | Menganggap selisih KNN di desimal ke-4 sebagai kesalahan — itu noise tie jarak (§3.4 poin 8) |
| Simpan angka ke `Results/results_sk{n}.csv` milik notebook sendiri                                                  | Menulis ke CSV / notebook skenario orang lain                                               |
| Bandingkan model terbaik dengan `Naive (Hectares)`, bukan hanya antar model                                         | Menyebut "model X terbaik" kalau tidak mengalahkan baseline                                 |
| Kalau best param jatuh di ujung grid → perluas grid & run ulang (kecuali batas alami, lihat §7)                     | Menulis angka di laporan yang tidak ada di CSV                                              |
| Update hasil & progres **di grup** (format §10, Fase 2)                                                            | Menulis angka hasil atau status progres di roadmap                                          |

### Template kode inti (sudah diuji — salin ini supaya semua notebook konsisten)

> Contoh di bawah = target kg, dedup, `RepeatedKFold 5×3` (setup Sk 2), lengkap sampai menyimpan CSV sesuai skema baku.
> Sesuaikan `RESULTS_CSV`, `scenario`, `setup`, `evaluation`, dan `target` dengan skenariomu (§7).
> Jalan dari root repo maupun dari folder `Modeling/`. **Tidak perlu menunggu `utils.py`.**
> Kalau menyalin dari notebook teman, pastikan notebook itu sudah mengikuti semua aturan di atas.

```python
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.model_selection import RepeatedKFold, cross_validate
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

# Path relatif: notebook bisa dijalankan dari root repo maupun dari folder Modeling/
ROOT = Path.cwd() if (Path.cwd() / 'Dataset').exists() else Path.cwd().parent
RESULTS_CSV = ROOT / 'Results' / 'results_skN.csv'      # ← ganti N: sk1 / sk2 / sk3 / sk4 / sk5_6

data = pd.read_csv(ROOT / 'Dataset' / 'Paddy' / 'paddydataset.csv')
data.columns = data.columns.str.strip()                  # 'Hectares ' -> 'Hectares'
data = data.drop_duplicates().reset_index(drop=True)     # SEBELUM split / CV

X = data.drop(columns=[TARGET]); y = data[TARGET]
cat_cols = X.select_dtypes(exclude='number').columns.tolist()   # aman untuk pandas 2 & 3
num_cols = [c for c in X.columns if c not in cat_cols]

pre = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
])

def build(model):
    return TransformedTargetRegressor(make_pipeline(pre, model), transformer=StandardScaler())

models = {
    # Baseline baku (lihat "Definisi baku"): rata-rata target per nilai Hectares
    'Naive (Hectares)': make_pipeline(
        ColumnTransformer([('ha', OneHotEncoder(handle_unknown='ignore'), ['Hectares'])]),
        LinearRegression()),
    'LR':  build(LinearRegression()),
    'KNN': build(KNeighborsRegressor(algorithm='kd_tree')),
    'DT':  build(DecisionTreeRegressor(random_state=RS)),
    'RF':  build(RandomForestRegressor(random_state=RS, n_jobs=-1)),
    'SVR': build(SVR()),
}

cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=RS)   # sudah di-shuffle; JANGAN cv=5
scoring = {'r2': 'r2', 'mae': 'neg_mean_absolute_error',
           'rmse': 'neg_root_mean_squared_error', 'mse': 'neg_mean_squared_error'}

def summarize_cv(s):
    # hasil cross_validate -> mean & std (ddof=0) tiap metrik; skor 'neg_' dibalik jadi positif
    out = {}
    for k in ['r2', 'mae', 'rmse', 'mse']:
        v = s[f'test_{k}'] * (1 if k == 'r2' else -1)
        out[k.upper()], out[f'{k.upper()}_std'] = v.mean(), v.std()
    return out

tr_idx, te_idx = next(cv.split(X))   # ukuran train/test satu fold, untuk kolom n_train/n_test
results = []
for name, est in models.items():
    s = cross_validate(est, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    results.append({'scenario': '2', 'setup': 'kg | semua fitur | dedup | default',
                    'target': 'Paddy yield (kg)', 'evaluation': 'RepeatedKFold 5x3', 'model': name,
                    'n_train': len(tr_idx), 'n_test': len(te_idx), **summarize_cv(s)})

RESULT_COLS = ['scenario', 'setup', 'target', 'evaluation', 'model',
               'R2', 'R2_std', 'MAE', 'MAE_std', 'RMSE', 'RMSE_std', 'MSE', 'MSE_std',
               'n_train', 'n_test', 'notes']

def save_results(rows, path=RESULTS_CSV):
    df = pd.DataFrame(rows).reindex(columns=RESULT_COLS)
    df['scenario'] = df['scenario'].astype(str)
    df[['n_train', 'n_test']] = df[['n_train', 'n_test']].astype('Int64')   # 1870, bukan 1870.0
    df.round(6).to_csv(path, index=False)
    return df

save_results(results)[['model', 'R2', 'R2_std', 'MAE', 'MAE_std', 'RMSE']].round(4)
```

### Definisi baku (WAJIB sama di semua notebook, supaya CSV bisa digabung)

**1. Baseline `Naive (Hectares)`** = rata-rata target **per nilai Hectares** (1–6 ha) = `OneHotEncoder(['Hectares'])` + `LinearRegression` (kode di template atas). Berlaku untuk target kg **dan** kg/ha.
- Kenapa bukan `LinearRegression` dengan Hectares numerik? Versi numerik memaksa efek luas lahan jadi garis lurus, sehingga **terlalu lemah** dan membuat model terlihat lebih unggul dari kenyataannya.
- Versi numerik boleh ditampilkan **tambahan** (wajib di Sk 1, opsional di Sk 3) dengan nama `Naive (Hectares, linear)`, tapi perbandingan "model terbaik" selalu terhadap `Naive (Hectares)` baku.

**2. Skema CSV `Results/results_sk{n}.csv`** (kolom = `RESULT_COLS` di template)

| Kolom               | Nilai yang dipakai                                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scenario`          | string: `'1A'`, `'1B'`, `'2'`, `'3'`, `'4a'`, `'4b'`, `'4c'`, `'5'`, `'6'`                                                                                          |
| `target`            | `'Paddy yield (kg)'` atau `'yield_per_ha (kg/ha)'` (persis)                                                                                                         |
| `setup`             | `'<target> \| <fitur> \| <dup/dedup> \| <default/tuned>'`, contoh `'kg \| semua fitur \| dedup \| default'`                                                         |
| `evaluation`        | `'Holdout 80:20'`, `'Holdout 70:30'`, `'RepeatedKFold 5x3'`, `'CV 5-fold (train 80:20)'`, `'RepeatedKFold 5x3 (train 80:20)'`, `'LOGO Agriblock (...)'`            |
| `model`             | `'Naive (mean)'`, `'Naive (Hectares)'` (baku, rata-rata per ha), `'Naive (Hectares, linear)'` (hanya Sk 1, opsional di Sk 3), `'LR'`, `'Ridge'`, `'KNN'`, `'DT'`, `'RF'`, `'SVR'` |
| `*_std`             | `np.std` (ddof=0, default numpy/`cross_validate`); kosong untuk holdout tunggal                                                                                     |
| `n_train`, `n_test` | integer; simpan dengan `.astype('Int64')` supaya tidak jadi `1870.0` saat ada sel kosong                                                                            |

**3. Nama figur:** `Results/figures/sk{n}_<deskripsi>.png` (contoh `sk2_cv_boxplot.png`, `sk5_permutation_importance.png`).

---

## 7. Skenario Eksperimen

Skenario 1–4 **sama seperti proposal**. Skenario 5–6 adalah **tambahan inovasi**.

| #        | Nama                  | Setup                                                                                                                                                                                      | Tujuan                                                       | Output wajib                              |
| -------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------ | ----------------------------------------- |
| **1A**   | Replikasi paper       | Split 80:20 (`random_state=42`), **dengan** duplikat, semua fitur, default, target tidak di-scale; + `Naive (Hectares)` & `Naive (Hectares, linear)`; + varian dengan target scaling (K3) | Membuktikan kita bisa mereplikasi angka paper (termasuk SVR) | Tabel vs angka paper (§4)                 |
| **1B**   | Baseline bersih       | Sama dengan 1A tapi **dedup** + target scaling; + kedua baseline naif                                                                                                                      | Mengukur efek leakage & bug SVR                              | Tabel 1A vs 1B vs naif                    |
| **2**    | Proporsi split + CV   | Dedup, default, 5 model + `Naive (Hectares)`: holdout 80:20 vs 70:30 **+ `RepeatedKFold(5, 3)`** di seluruh data                                                                           | Stabilitas model; mean ± std                                 | Tabel + boxplot R² per model              |
| **3**    | Hyperparameter tuning | `GridSearchCV(cv=KFold(5, shuffle=True, random_state=42))` di data train 80:20; test hanya untuk evaluasi akhir                                                                             | Optimasi parameter                                           | Best params + skor sebelum/sesudah        |
| **4**    | Seleksi fitur         | Dedup, default, `RepeatedKFold(5, 3)`: (a) semua fitur, (b) buang 10 fitur redundan (Trash tetap, sampai diputuskan), (c) compact: Hectares + Agriblock + Variety + Soil Types + Nursery | Apakah fitur esensial saja cukup                             | Tabel (a)/(b)/(c)                         |
| **5** ⭐ | Target yield/ha       | Target = `yield / Hectares`, ulang Skenario 2–3 + varian `Hectares` di-one-hot                                                                                                             | Prediksi **produktivitas**, perbandingan model jadi bermakna | Tabel R²/MAE (kg/ha) + feature importance |
| **6** ⭐ | Generalisasi lokasi   | `LeaveOneGroupOut(groups=Agriblock)` pada target yield/ha                                                                                                                                  | Uji limitasi "region-specific" paper                         | R² per agriblock yang di-hold-out         |

### Grid tuning (Skenario 3 & 5)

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

> Prefix `regressor__` muncul karena model dibungkus `TransformedTargetRegressor`. Cek nama persisnya dengan `build(m).get_params().keys()`.

### Catatan per skenario

- **Sk 1A** adalah satu-satunya pengecualian aturan dedup & target scaling, karena sengaja meniru paper. Bandingkan hasilnya dengan tabel paper di §4 dan jelaskan selisihnya.
- **Sk 3:** test set dipakai **sekali** di akhir. Pilih model "terbaik" dari skor CV di data train (aturan §8), bukan dari skor test. Simpan best params ke `Results/sk3_best_params.json`.
- **Sk 4 (b):** `Trash` tetap ada sampai keputusan §3.4 poin 7.
- **Sk 5:** tuning dilakukan **sendiri** di target kg/ha (best params Sk 3 hanya pembanding, karena targetnya beda). Tambahkan varian `Hectares` di-one-hot, karena efek luas lahan ke yield/ha tidak linear. Permutation importance dihitung di **test/CV** (bukan train) dan **per kelompok fitur**, karena fitur yang saling berkorelasi (§3.4 poin 2–3) membuat importance per kolom menyesatkan.
- **Sk 6:** satu fold = satu Agriblock ditahan sebagai test. Laporkan R² per Agriblock + rata-rata ± std (ddof=0) dari 6 fold.

---

## 8. Metrik Evaluasi

| Metrik | Satuan                     | Fungsi di laporan                           |
| ------ | -------------------------- | ------------------------------------------- |
| MAE    | kg (atau kg/ha di Sk. 5–6) | Error rata-rata, mudah dijelaskan ke petani |
| MSE    | kg² (kg²/ha² di Sk. 5–6)   | Dilaporkan untuk kelengkapan                |
| RMSE   | kg (kg/ha di Sk. 5–6)      | Menghukum error besar                       |
| R²     | –                          | Proporsi variasi yang dijelaskan            |

- **Pemilihan model terbaik:** MAE terendah + R² tertinggi (sesuai proposal), **dengan syarat** selisihnya > 1 std CV. Kalau tidak, pilih model paling sederhana/interpretable dan tulis bahwa performanya setara.
- Model terbaik juga harus dibandingkan dengan `Naive (Hectares)`. Kalau tidak mengalahkannya (> 1 std), tulis apa adanya.
- Selalu tampilkan **baseline naif** di tabel yang sama.
- ⚠️ Koreksi PPT proposal: MSE **bukan** loss function semua model. RF/DT memakai squared error sebagai kriteria split, SVR memakai ε-insensitive loss, KNN tidak punya loss. Di laporan, tulis "MSE mengukur rata-rata kuadrat error".

---

## 9. Visualisasi Wajib untuk Laporan/PPT

| #   | Visualisasi                                                                                     | Dibuat di         |
| --- | ----------------------------------------------------------------------------------------------- | ----------------- |
| 1   | Distribusi target (histogram + KDE + boxplot) — `target_distribution.png`                       | EDA               |
| 2   | Hectares vs Yield (scatter + boxplot)                                                           | EDA               |
| 3   | Histogram yield per hektar                                                                      | EDA               |
| 4   | Bar chart R² semua model + garis baseline naif                                                  | Sk 1              |
| 5   | Boxplot R² dari CV per model                                                                    | Sk 2 (juga Sk 3 & 5) |
| 6   | Actual vs Predicted + residual plot model terbaik (seperti Fig. 1 & 3 paper)                    | Sk 3 (kg) & Sk 5 (kg/ha) |
| 7   | Tabel/bar perbandingan jumlah fitur vs R²                                                       | Sk 4              |
| 8   | Permutation importance **per kelompok** fitur, di test/CV (bukan train), target yield/ha        | Sk 5              |
| 9   | R² per agriblock yang di-hold-out                                                               | Sk 6              |

---

## 10. Pembagian Tugas & Alur Kerja

### 10.1 Siapa mengerjakan apa

| Anggota                               | Skenario | Yang dikerjakan (bagaimana)                                                                                                                                                         | Output                                                                       |
| ------------------------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Aira (Rafa Rizki Aira Swala)          | 1A & 1B  | Replikasi setup paper (dengan duplikat, target tidak di-scale, + varian target scaling), lalu baseline bersih (dedup + target scaling); kedua baseline naif; bandingkan dengan §4. Opsional: pindahkan template §6 ke `Modeling/utils.py` | `01_baseline_paper.ipynb`, `results_sk1.csv`, `sk1_*.png`                    |
| Gabby (Kadek Nathania Gavrila Astika) | 2        | Dedup, default: holdout 80:20 vs 70:30 + `RepeatedKFold(5, 3)` di seluruh data; mean ± std; boxplot R² per model                                                                    | `02_split_and_cv.ipynb`, `results_sk2.csv`, `sk2_*.png`                      |
| Toriq (A. Toriq Azhar)                | 3        | `GridSearchCV` (grid §7, `KFold` shuffle) di train 80:20 untuk KNN, DT, RF, SVR (+ Ridge opsional); skor sebelum/sesudah di test; cek "terbaik" dengan `RepeatedKFold` di train    | `03_tuning.ipynb`, `results_sk3.csv`, `sk3_best_params.json`, `sk3_*.png`    |
| Arfy (Dinnetza Araafya Yudetti)       | 4        | Dedup, default, `RepeatedKFold(5, 3)`: (a) semua fitur, (b) tanpa 10 fitur redundan, (c) compact 5 fitur                                                                            | `04_feature_selection.ipynb`, `results_sk4.csv`, `sk4_*.png`                 |
| Elyne (Maria Putu Evelyne C. P.)      | 5 & 6 ⭐ | Target yield/ha: CV + holdout + tuning + varian `Hectares` one-hot + permutation importance per kelompok; Leave-One-Agriblock-Out                                                   | `05_yield_per_ha.ipynb`, `results_sk5_6.csv`, `sk5_*.png`, `sk6_*.png`       |
| Semua                                 | –        | Cross-check notebook teman (Fase 3), laporan & PPT (Fase 5)                                                                                                                         | –                                                                            |

### 10.2 Alur kerja per fase

**Fase 1 — Persiapan**
1. `git checkout main && git pull`, lalu buat branch `nama/skenario-n` (§10.3).
2. Baca roadmap ini, terutama §3.4 (temuan struktural) dan §6 (aturan + template).
3. Buat notebook dari template §6 dan arahkan `RESULTS_CSV` ke file milikmu.

**Fase 2 — Eksperimen**
1. Kerjakan skenario sesuai §7, dengan aturan §6.
2. Simpan angka ke `Results/results_sk{n}.csv` milikmu, figur ke `Results/figures/sk{n}_*.png`.
3. Pastikan lolos **Restart & Run All**, lalu buka PR ke `main`.
4. Kirim update hasil **ke grup** (bukan ke roadmap), dengan format:
   ```
   [Sk n] <nama> — PR #<nomor>
   Model terbaik vs Naive (Hectares): <model> <R² ± std> vs <R² ± std> → selisih > / < 1 std
   Temuan utama: <1–2 kalimat>
   Kendala / pertanyaan: <kalau ada>
   ```

**Fase 3 — Cross-check (wajib sebelum integrasi)**

Tiap orang menjalankan ulang notebook satu teman, setelah PR teman itu di-merge:

| Pemeriksa | Memeriksa      |
| --------- | -------------- |
| Aira      | Sk 2 (Gabby)   |
| Gabby     | Sk 3 (Toriq)   |
| Toriq     | Sk 4 (Arfy)    |
| Arfy      | Sk 5–6 (Elyne) |
| Elyne     | Sk 1 (Aira)    |

Caranya:
1. Pastikan pekerjaanmu sendiri sudah di-commit (`git status` bersih), lalu `git checkout main && git pull`.
2. Jalankan notebook teman dengan **Restart & Run All**, tanpa mengubah isinya.
3. Bandingkan CSV hasil run ulang dengan CSV di repo: `git diff --stat -- 'Results/*.csv'`. Kosong = tereplikasi. Kalau ada beda, lihat barisnya dengan `git diff -- Results/results_skN.csv`.
   - Semua model kecuali KNN harus **sama persis** sampai desimal ke-4.
   - KNN boleh beda **±0,0005 R²** (MAE/RMSE KNN ikut bergeser sedikit), karena tie jarak (§3.4 poin 8).
4. Cek juga notebook itu terhadap checklist §11 (CV di-shuffle, `kd_tree`, label baku, baseline baku, dsb.).
5. Buang hasil run ulang: `git restore Modeling/ Results/`. **Jangan commit** apa pun dari notebook teman.
6. Lapor di grup: "✅ Sk n tereplikasi" atau daftar selisih/temuan. Pemilik notebook yang memperbaiki lalu PR ulang.

**Fase 4 — Integrasi**
- Syarat mulai: semua PR sudah di-merge, semua cross-check ✅, dan keputusan `Trash` (§3.4 poin 7) sudah diambil.
- Gabungkan semua `Results/results_sk*.csv` (kode di §2) menjadi tabel akhir per skenario.
- Siapa yang menggabungkan diputuskan di grup.

**Fase 5 — Laporan & PPT**
- Tiap PJ menulis bagian skenarionya sendiri: setup, hasil (angka **hanya** dari CSV), dan interpretasi terhadap `Naive (Hectares)`.
- Bersama: narasi utama & kesimpulan (§5), pembahasan kelemahan paper K1–K8 (§4), limitasi, dan revisi PPT proposal.
- Tutup dengan checklist §11.

### 10.3 Git workflow

- Sebelum mulai kerja: `git checkout main && git pull`, lalu buat branch baru dari situ.
- Nama branch: `nama/skenario-n` (contoh: `aira/skenario-1`, `gabby/skenario-2`), lalu buka **Pull Request ke `main`**.
- `git pull` saat berada di branch sendiri **tidak** meng-update `main` → selalu cek `git branch --show-current`.
- Jangan edit notebook atau CSV milik skenario orang lain (cross-check = jalankan saja, lalu `git restore`).
- Notebook harus lolos **Restart & Run All** sebelum PR.

---

## 11. Checklist Sebelum Submit

- [ ] Semua notebook jalan dari atas sampai bawah tanpa error (Restart & Run All)
- [ ] Path dataset lewat `ROOT / 'Dataset' / 'Paddy' / 'paddydataset.csv'` (template §6), bukan path laptop pribadi
- [ ] `random_state=42` di mana-mana
- [ ] Tidak ada fit preprocessing di luar Pipeline
- [ ] Semua CV memakai objek yang di-shuffle (tidak ada `cv=5` berbentuk angka)
- [ ] KNN memakai `algorithm='kd_tree'`
- [ ] Kolom CSV mengikuti `RESULT_COLS` dan label baku (§6 "Definisi baku")
- [ ] `Naive (Hectares)` **baku** (rata-rata per ha, one-hot) ada di setiap tabel, dan model terbaik dibandingkan dengannya
- [ ] Tidak ada best param di ujung grid (kecuali batas alami: `min_samples_leaf=1`, `max_depth=None`, `n_estimators`)
- [ ] Cross-check Fase 3 selesai untuk semua skenario
- [ ] Semua angka di laporan/PPT cocok dengan `Results/results_sk*.csv`
- [ ] Keputusan soal `Trash` sudah diambil dan ditulis (§3.4 poin 7)
- [ ] Hasil skenario 1A dibandingkan dengan angka paper (dan selisihnya dijelaskan)
- [ ] Limitasi ditulis: dataset India, cuaca = proxy agriblock, fitur input proporsional terhadap luas lahan, LOGO hanya 6 lokasi
- [ ] Revisi kecil PPT: tipe data (19 int, 18 float, 8 kategorikal), flowchart memuat 5 model (bukan 3), deskripsi MSE

---

## 12. Referensi

1. C. C. Sitohang, F. Kinkin, Budiman, "Comparative Analysis of Machine Learning Regression Models for Paddy Yield Prediction," _BIMA_, vol. 1, no. 3, 2026. doi:10.65780/bima.v1i3.17
2. S. Yohandoko, Supriyanto, "Panel Data Analysis on Rice (Paddy) Production in Indonesia 2018–2021," _IJMSC_, vol. 1, no. 3, pp. 44–53, 2023. doi:10.46336/ijmsc.v1i3.27
3. UCI ML Repository — Paddy Dataset: https://archive.ics.uci.edu/dataset/1186/paddy+dataset
