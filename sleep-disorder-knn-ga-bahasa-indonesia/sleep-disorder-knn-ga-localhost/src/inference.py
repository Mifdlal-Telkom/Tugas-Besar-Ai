from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .data import get_features_and_target, load_dataset

DATASET_LABELS = {
    "insomnia": "Insomnia — Dataset Onidra",
    "sleep_lifestyle": "Kesehatan dan Gaya Hidup Tidur",
}
MODEL_LABELS = {
    "baseline": "KNN Dasar",
    "ga": "KNN + Algoritma Genetika",
}


def canonical_dataset_name(dataset_name: str) -> str:
    name = dataset_name.strip().lower()
    if name in {"insomnia", "onidra"}:
        return "insomnia"
    if name in {"sleep", "sleep_apnea", "sleep_lifestyle", "lifestyle"}:
        return "sleep_lifestyle"
    raise ValueError("Pilih dataset 'insomnia' atau 'sleep_lifestyle'.")


def get_reference_features(dataset_name: str) -> pd.DataFrame:
    """Muat data sumber hanya untuk memperoleh susunan kolom dan kategori masukan model."""
    canonical = canonical_dataset_name(dataset_name)
    df, target = load_dataset(canonical)
    X, _ = get_features_and_target(df, target, canonical)
    return X


def get_model_path(dataset_name: str, model_type: str) -> Path:
    canonical = canonical_dataset_name(dataset_name)
    if model_type not in {"baseline", "ga"}:
        raise ValueError("Jenis model harus 'baseline' atau 'ga'.")
    suffix = "knn_baseline" if model_type == "baseline" else "knn_ga"
    return MODELS_DIR / f"{canonical}_{suffix}.joblib"


def load_trained_model(dataset_name: str, model_type: str) -> dict[str, Any]:
    """Muat model tersimpan dan seragamkan struktur berkas modelnya."""
    path = get_model_path(dataset_name, model_type)
    if not path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan: {path.name}. Jalankan pelatihan terlebih dahulu "
            "dengan perintah `python main.py --dataset all`."
        )
    saved = joblib.load(path)
    if model_type == "ga":
        if not isinstance(saved, dict) or "model" not in saved:
            raise ValueError(f"Format berkas model GA tidak valid: {path.name}")
        model = saved["model"]
        selected = list(saved.get("selected_features", []))
        best_k = saved.get("best_k")
    else:
        model = saved
        selected = list(getattr(model, "feature_names_in_", []))
        best_k = getattr(getattr(model, "named_steps", {}).get("knn", None), "n_neighbors", None)

    return {
        "model": model,
        "selected_features": selected,
        "best_k": best_k,
        "path": path,
        "dataset": canonical_dataset_name(dataset_name),
        "model_type": model_type,
    }


def input_schema(dataset_name: str) -> list[dict[str, Any]]:
    """Kembalikan daftar kolom, kategori, dan nilai awal untuk formulir Streamlit."""
    X = get_reference_features(dataset_name)
    schema: list[dict[str, Any]] = []
    for col in X.columns:
        series = X[col]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").dropna()
            if values.empty:
                default, minimum, maximum = 0.0, 0.0, 100.0
            else:
                default = float(values.median())
                minimum = float(values.min())
                maximum = float(values.max())
            is_integer = pd.api.types.is_integer_dtype(series)
            # Streamlit mengharuskan value/min/max/step menggunakan tipe numerik yang sama.
            step = 1 if is_integer else 0.1
            # Batas masukan praktis untuk fitur numerik yang digunakan dalam proyek ini.
            # Prediksi melalui CSV tidak dibatasi oleh rentang tampilan formulir ini.
            practical_limits = {
                "Age": (0, 120),
                "Sleep Duration": (0, 24),
                "Quality of Sleep": (0, 10),
                "Physical Activity Level": (0, 1440),
                "Stress Level": (0, 10),
                "Heart Rate": (25, 250),
                "Daily Steps": (0, 100000),
                "Systolic_BP": (50, 260),
                "Diastolic_BP": (25, 180),
            }
            minimum, maximum = practical_limits.get(col, (minimum, maximum))
            schema.append({
                "name": col,
                "kind": "number",
                "default": int(round(default)) if is_integer else round(default, 2),
                "minimum": int(np.floor(minimum)) if is_integer else float(minimum),
                "maximum": int(np.ceil(maximum)) if is_integer else float(maximum),
                "step": step,
                "integer": is_integer,
            })
        else:
            values = sorted(series.dropna().astype(str).unique().tolist())
            mode = series.dropna().astype(str).mode()
            default = str(mode.iloc[0]) if not mode.empty else (values[0] if values else "")
            schema.append({
                "name": col,
                "kind": "category",
                "options": values or ["Tidak diketahui"],
                "default": default,
            })
    return schema


def default_input_row(dataset_name: str) -> dict[str, Any]:
    return {item["name"]: item["default"] for item in input_schema(dataset_name)}


def input_template(dataset_name: str) -> pd.DataFrame:
    """Buat templat CSV satu baris dengan kolom prediktor yang diwajibkan."""
    return pd.DataFrame([default_input_row(dataset_name)])


def normalize_prediction_frame(dataset_name: str, incoming: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Periksa data masukan pengguna dan sesuaikan urutan kolom dengan fitur saat pelatihan.

    Untuk dataset Kesehatan dan Gaya Hidup Tidur, kolom gabungan `Blood Pressure` seperti 120/80 juga
    dapat diterima dan dipisahkan menjadi Systolic_BP serta Diastolic_BP.
    """
    canonical = canonical_dataset_name(dataset_name)
    if incoming is None or incoming.empty:
        raise ValueError("Berkas atau masukan tidak berisi baris data.")

    frame = incoming.copy()
    frame.columns = [str(c).strip() for c in frame.columns]
    # Terima juga variasi ejaan kolom yang terdapat pada berkas sumber.
    if "Place_of_ Education" in frame.columns and "Place_of_Education" not in frame.columns:
        frame = frame.rename(columns={"Place_of_ Education": "Place_of_Education"})

    if canonical == "sleep_lifestyle" and "Blood Pressure" in frame.columns:
        bp = frame["Blood Pressure"].astype(str).str.extract(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
        if "Systolic_BP" not in frame.columns:
            frame["Systolic_BP"] = pd.to_numeric(bp[0], errors="coerce")
        if "Diastolic_BP" not in frame.columns:
            frame["Diastolic_BP"] = pd.to_numeric(bp[1], errors="coerce")
        frame = frame.drop(columns=["Blood Pressure"])

    reference = get_reference_features(canonical)
    required = list(reference.columns)
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(
            "Kolom masukan belum lengkap. Kolom yang wajib tersedia: " + ", ".join(missing)
        )
    extra = [col for col in frame.columns if col not in required]
    frame = frame.loc[:, required].copy()

    for col in required:
        if pd.api.types.is_numeric_dtype(reference[col]):
            frame[col] = frame[col].replace(r"^\s*$", np.nan, regex=True)
            original_nonempty = frame[col].notna()
            converted = pd.to_numeric(frame[col], errors="coerce")
            invalid = original_nonempty & converted.isna()
            if invalid.any():
                raise ValueError(
                    f"Kolom numerik '{col}' berisi nilai yang tidak dapat dibaca sebagai angka. "
                    f"Contoh: {frame.loc[invalid, col].iloc[0]}"
                )
            frame[col] = converted
        else:
            frame[col] = frame[col].map(
                lambda value: np.nan if pd.isna(value) or str(value).strip() == "" else str(value).strip()
            )

    return frame, extra


def predict_records(
    dataset_name: str,
    model_type: str,
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prediksi satu atau beberapa data baru menggunakan model yang sudah dilatih."""
    artifact = load_trained_model(dataset_name, model_type)
    X_new, ignored_columns = normalize_prediction_frame(dataset_name, records)
    selected_features = artifact["selected_features"]
    if not selected_features:
        selected_features = list(X_new.columns)

    absent_selected = [c for c in selected_features if c not in X_new.columns]
    if absent_selected:
        raise ValueError(f"Fitur model tidak tersedia pada data masukan: {absent_selected}")

    model_input = X_new.loc[:, selected_features]
    model = artifact["model"]
    predictions = model.predict(model_input)
    output = pd.DataFrame({"predicted_class": pd.Series(predictions).astype(str)})

    # Skor ini adalah nilai keluaran tertinggi model untuk kelas, bukan probabilitas klinis
    # yang telah dikalibrasi atau ukuran kepastian diagnosis.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)
        output["model_score_percent"] = (np.max(probabilities, axis=1) * 100).round(2)

    metadata = {
        "dataset": artifact["dataset"],
        "model_type": artifact["model_type"],
        "model_path": str(artifact["path"]),
        "best_k": artifact["best_k"],
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "ignored_extra_columns": ignored_columns,
        "rows_predicted": int(len(output)),
    }
    return output, metadata
