"""Eksperimen berulang (banyak seed) agar perbandingan metode tidak bergantung
pada satu pembagian data yang kebetulan.

Jalankan bertahap (tiap seed ~20 detik):
    python repeated_experiment.py run 0 10     # seed 0..9
    python repeated_experiment.py run 10 20
    python repeated_experiment.py run 20 30
    python repeated_experiment.py report       # ringkasan + gambar
"""
import sys, os, json
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from preprocessing import load_and_clean, FEATURES
from experiment import run_experiment

RAW = "outputs/ulangan_raw.csv"
MASKS = "outputs/ulangan_masks.json"


def run(start, end):
    X_df, y, _ = load_and_clean("data/Sleep_health_and_lifestyle_dataset.csv")
    rows = pd.read_csv(RAW).to_dict("records") if os.path.exists(RAW) else []
    masks = json.load(open(MASKS)) if os.path.exists(MASKS) else {}
    for seed in range(start, end):
        r = run_experiment(X_df, y, seed=seed)
        masks[str(seed)] = {"ga": r["ga_mask"].tolist(), "mi": r["mi_mask"].tolist()}
        for m, v in r["methods"].items():
            rows.append({"seed": seed, "metode": m, "k": v["k"], "n_fitur": v["n_features"],
                         **{f"test_{a}": v["test"][a] for a in ["accuracy", "precision", "recall", "f1"]}})
        print("seed", seed, "selesai |", r["selected"], flush=True)
    pd.DataFrame(rows).to_csv(RAW, index=False)
    json.dump(masks, open(MASKS, "w"))


def report():
    df = pd.read_csv(RAW)
    masks = json.load(open(MASKS))
    n = df.seed.nunique()
    summ = (df.groupby("metode")[["n_fitur", "test_accuracy", "test_precision", "test_recall", "test_f1"]]
              .agg(["mean", "std"]).round(3))
    print(f"Jumlah pengulangan: {n}\n"); print(summ.to_string())
    summ.to_csv("outputs/ringkasan_ulangan.csv")

    # uji berpasangan (seed yang sama) GA vs semua fitur dan GA vs Filter MI
    piv = df.pivot(index="seed", columns="metode", values="test_f1")
    for other in ["KNN semua fitur", "KNN + Filter MI"]:
        d = piv["KNN + GA"] - piv[other]
        t, p = stats.ttest_rel(piv["KNN + GA"], piv[other])
        w = stats.wilcoxon(piv["KNN + GA"], piv[other]).pvalue
        print(f"\nGA vs {other}: selisih F1 rata-rata = {d.mean():+.3f} "
              f"(GA lebih baik di {(d > 0).sum()}/{n} seed, imbang {(d == 0).sum()}) | "
              f"paired t p={p:.4f} | Wilcoxon p={w:.4f}")

    # boxplot
    order = ["KNN semua fitur", "KNN + Filter MI", "KNN + GA"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, ttl in zip(axes, ["test_accuracy", "test_f1"], ["Akurasi uji", "F1-macro uji"]):
        ax.boxplot([df[df.metode == m][col] for m in order], tick_labels=order, showmeans=True)
        ax.set_title(f"{ttl} ({n} pembagian data acak)"); ax.grid(alpha=.3)
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig("outputs/perbandingan_metode.png", dpi=200)

    # frekuensi fitur dipilih
    freq = pd.DataFrame({"GA": np.mean([m["ga"] for m in masks.values()], axis=0),
                         "Filter MI": np.mean([m["mi"] for m in masks.values()], axis=0)},
                        index=FEATURES).sort_values("GA")
    print("\nFrekuensi fitur dipilih (0-1):\n", freq.round(2).to_string())
    freq.round(3).to_csv("outputs/frekuensi_fitur.csv")
    ax = freq["GA"].plot.barh(figsize=(6.5, 4.5), color="#1f77b4")
    ax.set_xlabel(f"Proporsi dari {n} run di mana fitur dipilih GA"); ax.set_xlim(0, 1)
    ax.set_title("Stabilitas seleksi fitur GA"); plt.tight_layout()
    plt.savefig("outputs/frekuensi_fitur.png", dpi=200)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report()
