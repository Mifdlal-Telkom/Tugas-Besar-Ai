"""Eksperimen utama (1 kali jalan, seed tetap) + semua gambar untuk laporan.

Jalankan:  python main.py
"""
import sys, json
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import load_and_clean, FEATURES, CLASS_NAMES
from experiment import run_experiment

SEED = 42
X_df, y, info = load_and_clean("data/Sleep_health_and_lifestyle_dataset.csv")
print(f"Baris mentah: {info['rows_raw']} | setelah buang duplikat: {info['rows_clean']}")
print("Distribusi kelas:", dict(zip(CLASS_NAMES, np.bincount(y))))

res = run_experiment(X_df, y, seed=SEED, verbose=True)
print("Ukuran train/val/test:", res["sizes"])
print(f"GA: {res['n_selected']} dari {len(FEATURES)} fitur dipilih -> {res['selected']}")
print(f"Jumlah fitness yang dihitung (unik): {res['ga'].n_evaluations_}\n")

rows = []
for m, r in res["methods"].items():
    rows.append({"Metode": m, "Jumlah fitur": r["n_features"], "K": r["k"],
                 "CV F1 (latih)": r["cv_f1"],
                 "Val Acc": r["val"]["accuracy"],
                 "Test Acc": r["test"]["accuracy"], "Test Precision": r["test"]["precision"],
                 "Test Recall": r["test"]["recall"], "Test F1": r["test"]["f1"]})
tab = pd.DataFrame(rows).round(3)
print(tab.to_string(index=False))
tab.to_csv("outputs/hasil_utama.csv", index=False)
res["ga"].history_.to_csv("outputs/riwayat_ga.csv", index=False)

# ---- Gambar 1: konvergensi GA ---------------------------------------------
h = res["ga"].history_
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(h.generation, h.best_fitness, label="Fitness terbaik", lw=2)
ax.plot(h.generation, h.mean_fitness, label="Rata-rata populasi", lw=2, ls="--")
ax.set_xlabel("Generasi"); ax.set_ylabel("Fitness"); ax.set_title("Konvergensi Algoritma Genetika")
ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("outputs/konvergensi_ga.png", dpi=200)

# ---- Gambar 2: confusion matrix (semua fitur vs GA) -----------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, m in zip(axes, ["KNN semua fitur", "KNN + GA"]):
    sns.heatmap(res["methods"][m]["test"]["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax, cbar=False)
    ax.set_title(f"{m}\nAkurasi uji = {res['methods'][m]['test']['accuracy']:.3f}")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
fig.tight_layout(); fig.savefig("outputs/confusion_matrix.png", dpi=200)

# ---- Gambar 3: fitur terpilih ---------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(FEATURES, res["ga_mask"], color=["#1f77b4" if b else "#cccccc" for b in res["ga_mask"]])
ax.set_xticks([0, 1]); ax.set_xticklabels(["dibuang", "dipilih"]); ax.invert_yaxis()
ax.set_title("Fitur terpilih oleh GA"); fig.tight_layout(); fig.savefig("outputs/fitur_terpilih.png", dpi=200)

json.dump({"selected": res["selected"], "table": tab.to_dict("records")},
          open("outputs/hasil_utama.json", "w"), indent=2)
print("\nSelesai. Output di folder outputs/")
