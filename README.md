# AdaptLearn AI
Student Adaptability Level Classification in Online Learning Using Random Forest and XGBoost

## Cara menjalankan
    pdm install
    pdm run python train.py
    pdm run streamlit run app.py

## Data
Students Adaptability Level in Online Education (Kaggle, mdmahmudulhasansuzan):
https://www.kaggle.com/datasets/mdmahmudulhasansuzan/students-adaptability-level-in-online-education
Salinan diambil dari repositori GitHub Saba-Gul. 1.205 baris, 13 fitur kategori,
target Low / Moderate / High. Hanya 256 pola fitur yang unik.

## Metode
- Ordinal encoding dan bobot kelas seimbang; 5-fold cross-validation.
- Skema utama (StratifiedGroupKFold): pola fitur yang sama tidak boleh ada di latih dan uji.
- Split acak ditampilkan sebagai pembanding.

## Hasil
| Model | Skema | Accuracy | Balanced acc. | F1 macro |
|---|---|---|---|---|
| Random Forest | Pola baru | 0.593 | 0.518 | 0.530 |
| Random Forest | Split acak | 0.889 | 0.923 | 0.857 |
| XGBoost | Pola baru | 0.613 | 0.538 | 0.533 |
| XGBoost | Split acak | 0.815 | 0.869 | 0.786 |

Skor split acak tinggi karena baris kembar muncul di data latih dan uji. Untuk siswa
dengan pola baru, perkiraan yang lebih jujur adalah skema utama.
