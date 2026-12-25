import unittest

from src.data import load_dataset, get_features_and_target, split_dataset, get_group_ids


class DatasetLoadingTests(unittest.TestCase):
    def test_onidra_loads_with_four_target_classes(self):
        df, target = load_dataset("insomnia")
        X, y = get_features_and_target(df, target, "insomnia")
        self.assertEqual(len(df), 10008)
        self.assertEqual(y.nunique(), 4)
        self.assertNotIn("Participant ID", X.columns)
        self.assertNotIn("Doctor Opinion Anxiety", X.columns)
        self.assertFalse(any(c.startswith("ISI") or c.startswith("HAM") or c.startswith("AD") for c in X.columns))

    def test_sleep_lifestyle_loads_with_three_target_classes(self):
        df, target = load_dataset("sleep_lifestyle")
        X, y = get_features_and_target(df, target, "sleep_lifestyle")
        self.assertEqual(len(df), 374)
        self.assertEqual(y.nunique(), 3)
        self.assertNotIn("Person ID", X.columns)
        self.assertIn("Systolic_BP", X.columns)
        self.assertIn("Diastolic_BP", X.columns)
        X_train, X_test, y_train, y_test = split_dataset(
            X, y, dataset_name="sleep_lifestyle"
        )
        train_groups = set(get_group_ids(X_train))
        test_groups = set(get_group_ids(X_test))
        self.assertEqual(len(train_groups.intersection(test_groups)), 0)


if __name__ == "__main__":
    unittest.main()
