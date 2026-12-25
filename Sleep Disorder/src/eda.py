from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR, RESULTS_DIR
from .data import load_dataset, get_features_and_target


def run_eda(dataset_name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df, target = load_dataset(dataset_name)
    canonical_name = "insomnia" if dataset_name in {"insomnia", "onidra"} else "sleep_lifestyle"
    X, y = get_features_and_target(df, target, canonical_name)

    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_values": [int(df[c].isna().sum()) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    summary.to_csv(RESULTS_DIR / f"{canonical_name}_eda_columns.csv", index=False)
    y.value_counts().rename_axis("class").reset_index(name="count").to_csv(
        RESULTS_DIR / f"{canonical_name}_class_distribution.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    y.value_counts().sort_values(ascending=False).plot(kind="bar", ax=ax)
    ax.set_title(f"Distribusi kelas target — {canonical_name}")
    ax.set_xlabel("Kategori target")
    ax.set_ylabel("Jumlah data")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{canonical_name}_class_distribution.png", dpi=160)
    plt.close(fig)

    print(f"Dataset: {canonical_name}")
    print(f"Jumlah baris: {len(df):,}")
    print(f"Jumlah fitur masukan: {X.shape[1]}")
    print("Distribusi kelas target:")
    print(y.value_counts().to_string())
    print(f"Ringkasan kolom tersimpan di: outputs/results/{canonical_name}_eda_columns.csv")
    return df, X, y
