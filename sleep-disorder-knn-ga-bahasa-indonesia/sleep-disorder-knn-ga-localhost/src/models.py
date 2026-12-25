from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


def build_knn_pipeline(X, k: int, weights: str = "distance") -> Pipeline:
    """Buat pipeline preprocessing dan KNN. Pelatihan hanya menggunakan data latih yang diberikan."""
    if k < 1:
        raise ValueError("Nilai K harus minimal 1.")
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(X)),
            ("knn", KNeighborsClassifier(
                n_neighbors=int(k),
                weights=weights,
                metric="minkowski",
                p=2,
                n_jobs=1,
            )),
        ]
    )
