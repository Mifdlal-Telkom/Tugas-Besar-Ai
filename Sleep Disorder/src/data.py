from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

from .config import DATA_DIR, RANDOM_STATE, TEST_SIZE

INSOMNIA_TARGET = "Doctor Opinion Insomnia"
SLEEP_TARGET = "Sleep Disorder"


def load_insomnia_dataset(path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Muat dataset Onidra dan siapkan tabel untuk pemodelan.

    Target: label Doctor Opinion Insomnia yang diberikan oleh klinisi.
    Participant ID dan Doctor Opinion Anxiety dikeluarkan dari fitur prediktor.
    """
    file_path = Path(path) if path else DATA_DIR / "insomnia" / "Onidra_Raw_Dataset.xlsx"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Berkas Onidra tidak ditemukan: {file_path}. "
            "Pastikan file berada di data/raw/insomnia/."
        )

    df = pd.read_excel(file_path)
    df.columns = [str(c).strip().replace("Place_of_ Education", "Place_of_Education") for c in df.columns]

    required = {INSOMNIA_TARGET, "Participant ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib Onidra tidak ditemukan: {sorted(missing)}")

    # Rapikan kolom teks tanpa mengubah nilai yang kosong.
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # Seragamkan penulisan label target tanpa mengubah empat kategorinya.
    target_map = {
        "no_insomnia": "No insomnia",
        "subthreshold_insomnia": "Subthreshold insomnia",
        "moderate_insomnia": "Moderate insomnia",
        "severe_insomnia": "Severe insomnia",
    }
    df[INSOMNIA_TARGET] = (
        df[INSOMNIA_TARGET].astype(str).str.strip().str.lower().map(target_map)
    )
    if df[INSOMNIA_TARGET].isna().any():
        bad = df.loc[df[INSOMNIA_TARGET].isna(), INSOMNIA_TARGET].head().tolist()
        raise ValueError(f"Label insomnia kosong atau tidak dikenali. Contoh: {bad}")

    # Satu jawaban HAM3 yang kosong pada berkas sumber ditulis menggunakan tanda titik.
    # Ubah kolom skor kuesioner menjadi numerik; nilai kosong akan ditangani oleh imputasi.
    score_columns = (
        [f"ISI{i}" for i in range(1, 8)]
        + [f"HAM{i}" for i in range(1, 15)]
        + [f"AD{i}" for i in range(8, 13)]
    )
    for col in score_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df, INSOMNIA_TARGET


def load_sleep_lifestyle_dataset(path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Muat berkas CSV Kesehatan dan Gaya Hidup Tidur yang disertakan.

    Label teks 'None' tetap dipertahankan sebagai kategori target yang sah.
    Tekanan darah dipisahkan menjadi fitur numerik sistolik dan diastolik.
    """
    file_path = Path(path) if path else DATA_DIR / "sleep_lifestyle" / "Sleep_health_and_lifestyle_dataset.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Berkas dataset Kesehatan dan Gaya Hidup Tidur tidak ditemukan: {file_path}. "
            "Pastikan file berada di data/raw/sleep_lifestyle/."
        )

    # keep_default_na=False diperlukan karena pandas dapat menafsirkan teks
    # target 'None' sebagai nilai yang hilang.
    df = pd.read_csv(file_path, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]

    required = {SLEEP_TARGET, "Person ID", "Blood Pressure"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib dataset Kesehatan dan Gaya Hidup Tidur tidak ditemukan: {sorted(missing)}")

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    bp = df["Blood Pressure"].astype(str).str.extract(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
    df["Systolic_BP"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
    df = df.drop(columns=["Blood Pressure"])

    df[SLEEP_TARGET] = df[SLEEP_TARGET].replace({"": np.nan})
    if df[SLEEP_TARGET].isna().any():
        raise ValueError(
            "Terdapat baris tanpa label Sleep Disorder. Periksa sumber dataset; "
            "jangan otomatis mengubah label kosong menjadi 'None'."
        )

    valid_labels = {"None", "Insomnia", "Sleep Apnea"}
    observed = set(df[SLEEP_TARGET].astype(str).unique())
    if not observed.issubset(valid_labels):
        raise ValueError(f"Ditemukan label yang tidak dikenal pada Sleep Disorder: {observed - valid_labels}")

    return df, SLEEP_TARGET


def load_dataset(name: str) -> tuple[pd.DataFrame, str]:
    name = name.lower().strip()
    if name in {"insomnia", "onidra"}:
        return load_insomnia_dataset()
    if name in {"sleep", "sleep_apnea", "sleep_lifestyle", "lifestyle"}:
        return load_sleep_lifestyle_dataset()
    raise ValueError("Pilih dataset 'insomnia' atau 'sleep_lifestyle'.")


def get_features_and_target(df: pd.DataFrame, target: str, dataset_name: str):
    """Kembalikan X dan y dengan mengecualikan ID serta kandidat fitur yang dapat menyebabkan kebocoran target."""
    excluded = {target}
    if dataset_name == "insomnia":
        excluded.update({"Participant ID", "Doctor Opinion Anxiety"})
        # Deskripsi Onidra menyebut label klinisi sebagian didasarkan pada ISI, HAM-A,
        # dan indikator perilaku. Keluarkan instrumen pembentuk label tersebut
        # dari fitur prediktor untuk mengurangi kebocoran tidak langsung terhadap target.
        excluded.update([f"ISI{i}" for i in range(1, 8)])
        excluded.update([f"HAM{i}" for i in range(1, 15)])
        excluded.update([f"AD{i}" for i in range(1, 14)])
    elif dataset_name == "sleep_lifestyle":
        excluded.add("Person ID")

    X = df.drop(columns=[c for c in excluded if c in df.columns]).copy()
    y = df[target].astype(str).copy()

    # Teks kosong harus diperlakukan sebagai nilai fitur yang hilang.
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].replace(r"^\s*$", np.nan, regex=True)

    if X.shape[1] < 2:
        raise ValueError("Data harus memiliki sekurang-kurangnya dua fitur prediktor.")
    if y.isna().any():
        raise ValueError("Kolom target masih memiliki nilai kosong.")
    return X, y


def get_group_ids(X: pd.DataFrame) -> pd.Series:
    """Buat ID kelompok yang stabil untuk profil prediktor yang identik.

    Fungsi ini digunakan untuk tabel sintetis Kesehatan dan Gaya Hidup Tidur, ketika
    profil prediktor yang sama dapat muncul dengan Person ID yang berbeda.
    """
    normalized = X.copy()
    for col in normalized.columns:
        normalized[col] = normalized[col].astype("string").fillna("<MISSING>")
    return pd.util.hash_pandas_object(normalized, index=False).astype(str)


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str | None = None,
    test_size: float = TEST_SIZE,
):
    """Buat pembagian data berstrata yang dapat direproduksi.

    Onidra: pembagian acak berstrata 80:20 (satu baris untuk setiap Participant ID).
    Kesehatan dan Gaya Hidup Tidur: StratifiedGroupKFold berdasarkan profil prediktor identik agar
    profil yang sama tidak muncul pada data latih dan data uji.
    """
    if dataset_name in {"sleep_lifestyle", "sleep_apnea", "sleep"}:
        groups = get_group_ids(X)
        n_splits = max(2, round(1 / test_size))
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("Kebocoran kelompok terdeteksi pada pembagian dataset Kesehatan dan Gaya Hidup Tidur.")
        return (
            X.iloc[train_idx].copy(),
            X.iloc[test_idx].copy(),
            y.iloc[train_idx].copy(),
            y.iloc[test_idx].copy(),
        )

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
