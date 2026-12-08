"""Bukti pengaruh duplikat: KNN (semua fitur) dengan vs tanpa membuang duplikat."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from preprocessing import load_and_clean, build_design_matrix
from experiment import tune_k, evaluate, split_70_10_20

out = []
for dedup in [False, True]:
    X_df, y, info = load_and_clean("data/Sleep_health_and_lifestyle_dataset.csv", drop_duplicates=dedup)
    X, _, _ = build_design_matrix(X_df)
    acc = []
    for seed in range(30):
        tr, va, te = split_70_10_20(X, y, seed)
        model, k, _ = tune_k(X[tr], y[tr], seed)
        acc.append(evaluate(model, X[te], y[te])["accuracy"])
    out.append({"duplikat dibuang": dedup, "jumlah baris": info["rows_clean"],
                "akurasi uji (rata-rata 30 seed)": round(np.mean(acc), 3), "std": round(np.std(acc), 3)})
r = pd.DataFrame(out); print(r.to_string(index=False)); r.to_csv("outputs/cek_kebocoran_duplikat.csv", index=False)
