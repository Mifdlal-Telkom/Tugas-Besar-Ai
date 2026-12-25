import unittest

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.ga import GeneticFeatureKOptimizer
from src.models import build_knn_pipeline


class PipelineAndGeneticAlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X_num, y = make_classification(
            n_samples=90,
            n_features=4,
            n_informative=3,
            n_redundant=0,
            n_classes=2,
            weights=[0.5, 0.5],
            random_state=42,
        )
        cls.X = pd.DataFrame(X_num, columns=["age", "sleep_hours", "stress", "steps"])
        cls.X["occupation"] = np.where(cls.X["steps"] > 0, "A", "B")
        cls.y = pd.Series(y.astype(str), name="target")

    def test_knn_pipeline_fits_numeric_and_categorical_features(self):
        X_train, X_test, y_train, _ = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        model = build_knn_pipeline(X_train, k=3)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        self.assertEqual(len(predictions), len(X_test))
        self.assertTrue(set(predictions).issubset(set(self.y.unique())))

    def test_genetic_algorithm_returns_valid_subset_and_k(self):
        optimizer = GeneticFeatureKOptimizer(
            population_size=4,
            generations=1,
            k_values=[1, 3, 5],
            cv_splits=2,
            random_state=42,
        )
        result = optimizer.fit(self.X, self.y)
        self.assertGreaterEqual(len(result.selected_features), 1)
        self.assertTrue(set(result.selected_features).issubset(set(self.X.columns)))
        self.assertIn(result.best_k, [1, 3, 5])
        self.assertGreaterEqual(result.best_cv_macro_f1, 0.0)
        self.assertLessEqual(result.best_cv_macro_f1, 1.0)


if __name__ == "__main__":
    unittest.main()
