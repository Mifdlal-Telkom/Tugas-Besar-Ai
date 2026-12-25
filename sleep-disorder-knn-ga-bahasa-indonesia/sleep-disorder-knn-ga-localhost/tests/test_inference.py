import unittest
import pandas as pd

from src.inference import input_template, normalize_prediction_frame


class PredictionInputTests(unittest.TestCase):
    def test_insomnia_template_matches_training_schema(self):
        template = input_template("insomnia")
        normalized, extra = normalize_prediction_frame("insomnia", template)
        self.assertEqual(list(normalized.columns), list(template.columns))
        self.assertEqual(len(normalized), 1)
        self.assertEqual(extra, [])

    def test_sleep_lifestyle_accepts_combined_blood_pressure(self):
        template = input_template("sleep_lifestyle")
        row = template.iloc[0].to_dict()
        row["Blood Pressure"] = f"{row.pop('Systolic_BP')}/{row.pop('Diastolic_BP')}"
        row["Person ID"] = 9999
        incoming = pd.DataFrame([row])
        normalized, extra = normalize_prediction_frame("sleep_lifestyle", incoming)
        self.assertIn("Systolic_BP", normalized.columns)
        self.assertIn("Diastolic_BP", normalized.columns)
        self.assertIn("Person ID", extra)
        self.assertNotIn("Blood Pressure", normalized.columns)

    def test_missing_required_input_column_is_reported(self):
        template = input_template("insomnia").drop(columns=["Gender"])
        with self.assertRaisesRegex(ValueError, "Gender"):
            normalize_prediction_frame("insomnia", template)


if __name__ == "__main__":
    unittest.main()
