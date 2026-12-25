from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold

from .config import (
    BASELINE_CV_SPLITS, BASELINE_K_VALUES, FIGURES_DIR, MODELS_DIR,
    RANDOM_STATE, RESULTS_DIR, GA_POPULATION_SIZE, GA_GENERATIONS,
    GA_CV_SPLITS,
)
from .data import load_dataset, get_features_and_target, split_dataset, get_group_ids
from .ga import GeneticFeatureKOptimizer
from .metrics import evaluate_and_save
from .models import build_knn_pipeline


DATASET_DISPLAY_NAMES = {
    "insomnia": "Onidra — Klasifikasi Insomnia",
    "sleep_lifestyle": "Kesehatan dan Gaya Hidup Tidur (data sintetis)",
}


def _safe_mkdirs():
    for folder in [RESULTS_DIR, FIGURES_DIR, MODELS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def run_experiment(
    dataset_name: str,
    population_size: int = GA_POPULATION_SIZE,
    generations: int = GA_GENERATIONS,
    ga_cv_splits: int = GA_CV_SPLITS,
):
    _safe_mkdirs()
    df, target = load_dataset(dataset_name)
    canonical_name = "insomnia" if dataset_name in {"insomnia", "onidra"} else "sleep_lifestyle"
    X, y = get_features_and_target(df, target, canonical_name)
    X_train, X_test, y_train, y_test = split_dataset(X, y, dataset_name=canonical_name)

    # KNN Dasar: pilih nilai K melalui validasi silang yang hanya menggunakan data latih.
    baseline_splits = min(BASELINE_CV_SPLITS, int(y_train.value_counts().min()))
    groups_train = get_group_ids(X_train) if canonical_name == "sleep_lifestyle" else None
    if groups_train is None:
        baseline_cv = StratifiedKFold(
            n_splits=baseline_splits, shuffle=True, random_state=RANDOM_STATE
        )
    else:
        baseline_splits = min(baseline_splits, int(groups_train.nunique()))
        baseline_cv = StratifiedGroupKFold(
            n_splits=baseline_splits, shuffle=True, random_state=RANDOM_STATE
        )
    baseline_pipeline = build_knn_pipeline(X_train, k=BASELINE_K_VALUES[0])
    search = GridSearchCV(
        estimator=baseline_pipeline,
        param_grid={"knn__n_neighbors": BASELINE_K_VALUES},
        scoring="f1_macro",
        cv=baseline_cv,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train, groups=groups_train)
    best_baseline = search.best_estimator_
    baseline_metrics = evaluate_and_save(
        best_baseline, X_test, y_test, canonical_name, "KNN_Baseline", RESULTS_DIR
    )
    joblib.dump(best_baseline, MODELS_DIR / f"{canonical_name}_knn_baseline.joblib")

    # GA mengoptimalkan pemilihan kolom fitur dan nilai K; fitness dihitung melalui validasi silang pada data latih.
    ga = GeneticFeatureKOptimizer(
        population_size=population_size,
        generations=generations,
        cv_splits=ga_cv_splits,
        random_state=RANDOM_STATE,
    )
    ga_result = ga.fit(X_train, y_train, groups=groups_train)
    X_train_selected = X_train[ga_result.selected_features]
    X_test_selected = X_test[ga_result.selected_features]
    ga_pipeline = build_knn_pipeline(X_train_selected, k=ga_result.best_k)
    ga_pipeline.fit(X_train_selected, y_train)
    ga_metrics = evaluate_and_save(
        ga_pipeline, X_test_selected, y_test, canonical_name, "KNN_GA", RESULTS_DIR
    )
    joblib.dump(
        {"model": ga_pipeline, "selected_features": ga_result.selected_features,
         "best_k": ga_result.best_k, "dataset": canonical_name},
        MODELS_DIR / f"{canonical_name}_knn_ga.joblib",
    )

    history_df = pd.DataFrame(ga_result.history)
    history_df.to_csv(RESULTS_DIR / f"{canonical_name}_ga_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history_df["generation"], history_df["best_cv_macro_f1"], marker="o", label="F1 Makro CV terbaik")
    ax.plot(history_df["generation"], history_df["mean_fitness"], marker="s", label="Rata-rata fitness")
    ax.set_title(f"Perkembangan Algoritma Genetika — {canonical_name}")
    ax.set_xlabel("Generasi")
    ax.set_ylabel("Nilai")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{canonical_name}_ga_convergence.png", dpi=160)
    plt.close(fig)

    result = {
        "dataset": canonical_name,
        "dataset_display_name": DATASET_DISPLAY_NAMES[canonical_name],
        "rows": int(len(df)),
        "features_before_selection": int(X.shape[1]),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "target_column": target,
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        "baseline_best_k": int(search.best_params_["knn__n_neighbors"]),
        "baseline_cv_macro_f1": float(search.best_score_),
        "baseline_test": baseline_metrics,
        "ga_selected_features": ga_result.selected_features,
        "ga_best_k": int(ga_result.best_k),
        "ga_cv_macro_f1": float(ga_result.best_cv_macro_f1),
        "ga_test": ga_metrics,
        "ga_population_size": int(population_size),
        "ga_generations": int(generations),
        "note": (
            "Dataset sintetis; hasil hanya untuk demonstrasi metodologi."
            if canonical_name == "sleep_lifestyle"
            else "Dataset survei Onidra; prediksi bukan diagnosis medis."
        ),
    }

    (RESULTS_DIR / f"{canonical_name}_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def write_combined_summary(results: list[dict]):
    rows = []
    for result in results:
        for model_key, model_label in [("baseline_test", "KNN Dasar"), ("ga_test", "KNN + Algoritma Genetika")]:
            item = result[model_key]
            rows.append({
                "Dataset": result["dataset_display_name"],
                "Model": model_label,
                "Akurasi": item["accuracy"],
                "Presisi Makro": item["precision_macro"],
                "Recall Makro": item["recall_macro"],
                "F1 Makro": item["f1_macro"],
                "Jumlah Data Uji": item["test_samples"],
            })
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)


def run_all(
    datasets=("insomnia", "sleep_lifestyle"),
    population_size: int = GA_POPULATION_SIZE,
    generations: int = GA_GENERATIONS,
    ga_cv_splits: int = GA_CV_SPLITS,
):
    results = []
    for dataset in datasets:
        print(f"\\n===== Menjalankan eksperimen untuk dataset: {dataset} =====")
        result = run_experiment(
            dataset,
            population_size=population_size,
            generations=generations,
            ga_cv_splits=ga_cv_splits,
        )
        results.append(result)
        print(
            f"Selesai: {result['dataset_display_name']} | "
            f"F1 Makro KNN Dasar={result['baseline_test']['f1_macro']:.4f} | "
            f"F1 Makro KNN+GA={result['ga_test']['f1_macro']:.4f}"
        )
    write_combined_summary(results)
    return results
