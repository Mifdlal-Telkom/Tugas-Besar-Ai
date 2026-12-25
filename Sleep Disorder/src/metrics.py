from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_and_save(
    model,
    X_test,
    y_test,
    dataset_name: str,
    model_name: str,
    output_dir: str | Path,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(X_test)
    labels = sorted(set(y_test.astype(str)) | set(pd.Series(predictions).astype(str)))

    metrics = {
        "dataset": dataset_name,
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "test_samples": int(len(y_test)),
    }

    report = classification_report(
        y_test, predictions, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, predictions, labels=labels)

    safe_name = f"{dataset_name}_{model_name}".lower().replace(" ", "_").replace("+", "plus")
    (output_dir / f"{safe_name}_metrics.json").write_text(
        json.dumps({"metrics": metrics, "classification_report": report, "labels": labels},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(
        {"Label sebenarnya": y_test.astype(str).to_numpy(), "Hasil prediksi": pd.Series(predictions).astype(str).to_numpy()}
    ).to_csv(output_dir / f"{safe_name}_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Hasil prediksi",
        ylabel="Label sebenarnya",
        title=f"Matriks Konfusi — {dataset_name} / {model_name}",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    threshold = cm.max() / 2 if cm.size and cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_dir / f"{safe_name}_confusion_matrix.png", dpi=160)
    plt.close(fig)

    return metrics
