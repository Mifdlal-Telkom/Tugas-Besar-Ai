"""Pra-pemrosesan dataset Sleep Health and Lifestyle.

Catatan penting:
- Kelas "None" pada kolom Sleep Disorder dibaca pandas sebagai NaN jika tidak
  dihati-hati, karena itu dipakai keep_default_na=False.
- Dataset asli 374 baris, tetapi 242 di antaranya duplikat (di luar Person ID).
  Duplikat dibuang agar baris yang sama tidak muncul di data latih sekaligus
  data uji (data leakage).
"""
import numpy as np
import pandas as pd

# 12 fitur asli. Inilah yang menjadi "gen" pada kromosom algoritma genetika.
FEATURES = [
    "Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
    "Physical Activity Level", "Stress Level", "BMI Category",
    "Systolic BP", "Diastolic BP", "Heart Rate", "Daily Steps",
]

BMI_ORDINAL = {"Normal": 0, "Normal Weight": 0, "Overweight": 1, "Obese": 2}
OCCUPATION_MAP = {
    "Software Engineer": "Engineer",
    "Sales Representative": "Salesperson",
    "Scientist": "Other",
    "Manager": "Other",
}
OCCUPATIONS = ["Accountant", "Doctor", "Engineer", "Lawyer", "Nurse",
               "Salesperson", "Teacher", "Other"]
CLASS_NAMES = ["None", "Insomnia", "Sleep Apnea"]


def load_and_clean(path, drop_duplicates=True):
    df = pd.read_csv(path, keep_default_na=False)
    df = df.drop(columns="Person ID")

    bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
    df = df.drop(columns="Blood Pressure")

    df["BMI Category"] = df["BMI Category"].map(BMI_ORDINAL)
    df["Gender"] = (df["Gender"] == "Male").astype(int)
    df["Occupation"] = df["Occupation"].replace(OCCUPATION_MAP)

    n_before = len(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    info = {"rows_raw": n_before, "rows_clean": len(df)}

    y = df["Sleep Disorder"].map({c: i for i, c in enumerate(CLASS_NAMES)}).values
    return df[FEATURES], y, info


def build_design_matrix(X_df):
    """Ubah tabel fitur menjadi matriks numerik.

    Occupation di-one-hot, sehingga satu fitur asli bisa menempati beberapa
    kolom. Fungsi ini juga mengembalikan `groups`: groups[i] = indeks kolom
    milik fitur ke-i, supaya satu bit kromosom menyalakan/mematikan seluruh
    kolom fitur tersebut sekaligus.
    """
    cols, names, groups = [], [], []
    for feat in FEATURES:
        start = len(names)
        if feat == "Occupation":
            for occ in OCCUPATIONS:
                cols.append((X_df[feat] == occ).astype(float).values)
                names.append(f"Occupation={occ}")
        else:
            cols.append(X_df[feat].astype(float).values)
            names.append(feat)
        groups.append(list(range(start, len(names))))
    return np.column_stack(cols), names, groups


def mask_to_columns(mask, groups):
    return [c for bit, g in zip(mask, groups) if bit for c in g]
