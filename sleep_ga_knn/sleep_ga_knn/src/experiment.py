"""Satu kali eksperimen penuh: split -> GA seleksi fitur -> tuning K -> evaluasi."""
import numpy as np
from sklearn.model_selection import (train_test_split, RepeatedStratifiedKFold,
                                     GridSearchCV, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

from genetic_algorithm import GeneticFeatureSelector
from preprocessing import build_design_matrix, mask_to_columns, FEATURES

K_GRID = [1, 3, 5, 7, 9, 11, 13, 15]


def knn_pipeline(k=5):
    # Scaler berada di dalam pipeline -> hanya "belajar" dari data latih tiap fold
    return make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=k))


def split_70_10_20(X, y, seed):
    """70% latih, 10% validasi, 20% uji (stratified)."""
    idx = np.arange(len(y))
    tr_val, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(tr_val, test_size=0.125, stratify=y[tr_val],
                              random_state=seed)   # 0.125 * 80% = 10%
    return tr, va, te


def tune_k(Xtr, ytr, seed):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    gs = GridSearchCV(knn_pipeline(), {"kneighborsclassifier__n_neighbors": K_GRID},
                      scoring="f1_macro", cv=cv).fit(Xtr, ytr)
    return gs.best_estimator_, gs.best_params_["kneighborsclassifier__n_neighbors"], gs.best_score_


def evaluate(model, X, y):
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r,
            "f1": f, "cm": confusion_matrix(y, pred, labels=[0, 1, 2])}


def run_experiment(X_df, y, seed=42, pop_size=30, n_generations=30, alpha=0.95,
                   k_ga=5, cv_splits=5, cv_repeats=2, verbose=False):
    X, names, groups = build_design_matrix(X_df)
    n_feat = len(groups)
    tr, va, te = split_70_10_20(X, y, seed)
    Xtr, ytr = X[tr], y[tr]

    # ---- fungsi fitness GA: dihitung HANYA pada data latih -------------------
    cv = RepeatedStratifiedKFold(n_splits=cv_splits, n_repeats=cv_repeats,
                                 random_state=seed)

    def fitness(mask):
        cols = mask_to_columns(mask, groups)
        f1 = cross_val_score(knn_pipeline(k_ga), Xtr[:, cols], ytr,
                             cv=cv, scoring="f1_macro").mean()
        # reward akurasi, beri bonus kecil untuk subset yang lebih ringkas
        return alpha * f1 + (1 - alpha) * (1 - mask.sum() / n_feat)

    ga = GeneticFeatureSelector(fitness, n_feat, pop_size=pop_size,
                                n_generations=n_generations, random_state=seed).run()
    ga_mask = ga.best_mask_
    ga_cols = mask_to_columns(ga_mask, groups)
    n_sel = int(ga_mask.sum())

    # ---- pembanding 1: KNN semua fitur ---------------------------------------
    all_mask = np.ones(n_feat, dtype=int)
    all_cols = mask_to_columns(all_mask, groups)

    # ---- pembanding 2: filter Mutual Information, top-k (k sama dengan GA) ----
    mi = mutual_info_classif(MinMaxScaler().fit_transform(Xtr), ytr, random_state=seed)
    mi_feat = np.array([mi[g].sum() for g in groups])      # skor per fitur asli
    mi_mask = np.zeros(n_feat, dtype=int)
    mi_mask[np.argsort(-mi_feat)[:n_sel]] = 1
    mi_cols = mask_to_columns(mi_mask, groups)

    out = {"seed": seed, "ga": ga, "ga_mask": ga_mask, "mi_mask": mi_mask,
           "n_selected": n_sel, "selected": [FEATURES[i] for i in np.where(ga_mask)[0]],
           "methods": {}}
    for label, cols in [("KNN semua fitur", all_cols),
                        ("KNN + Filter MI", mi_cols),
                        ("KNN + GA", ga_cols)]:
        model, k, cv_f1 = tune_k(Xtr[:, cols], ytr, seed)
        out["methods"][label] = {"k": k, "cv_f1": cv_f1,
                                 "n_features": len(set(i for i, g in enumerate(groups)
                                                       if set(g) <= set(cols))),
                                 "val": evaluate(model, X[va][:, cols], y[va]),
                                 "test": evaluate(model, X[te][:, cols], y[te])}
    out["sizes"] = (len(tr), len(va), len(te))
    return out
