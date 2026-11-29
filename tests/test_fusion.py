import json
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd

from training import build_fusion_dataset as B
from training.integration import decide
from training.predict import FUSION_CSV, MODEL_PATH, load_model
from training.preprocessing import prepare_features
from training.rules import rule_based_level
from training.train_rf import train


class RuleTests(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(rule_based_level(0.9, 0.1, 30), "EMERGENCY")
        self.assertEqual(rule_based_level(0.9, 0.1, 5), "WARNING")
        self.assertEqual(rule_based_level(0.1, 0.8, 0), "WARNING")
        self.assertEqual(rule_based_level(0.1, 0.1, 100), "NORMAL")


class PreprocessingTests(unittest.TestCase):
    def test_valid(self):
        x = prepare_features({"fall_prob": 0.4}, {"anomaly_score": 0.2}, {"immobile_sec": 5})
        self.assertEqual(x, {"fall_prob": 0.4, "anomaly_score": 0.2, "immobile_sec": 5.0})

    def test_invalid_values_rejected(self):
        with self.assertRaises(ValueError):
            prepare_features({"fall_prob": 1.2}, {"anomaly_score": 0.2})
        with self.assertRaises(ValueError):
            prepare_features({"fall_prob": 0.2}, {"anomaly_score": 0.2}, {"immobile_sec": -1})
        with self.assertRaises(KeyError):
            prepare_features({}, {"anomaly_score": 0.2})


class DatasetTests(unittest.TestCase):
    def test_deterministic(self):
        pd.testing.assert_frame_equal(B.build(1), B.build(1))
        self.assertFalse(B.build(1).equals(B.build(2)))

    def test_shape_and_ranges(self):
        df = B.build()
        self.assertEqual(len(df), sum(s["n"] for s in B.SITUATIONS.values()))
        self.assertTrue(df.fall_prob.between(0, 1).all() and df.anomaly_score.between(0, 1).all())
        self.assertTrue(df.immobile_sec.between(0, B.IMMOBILE_CAP).all())
        self.assertEqual(set(df.alert_level), {"NORMAL", "WARNING", "EMERGENCY"})

    def test_labels_are_not_the_fallback_rule(self):
        """Les labels viennent des situations du protocole, pas de rules.py."""
        df = B.build()
        agree = (df.apply(lambda r: rule_based_level(r.fall_prob, r.anomaly_score, r.immobile_sec), axis=1)
                 == df.alert_level).mean()
        self.assertLess(agree, 0.90)

    def test_shipped_csv_matches_generator(self):
        shipped = pd.read_csv(FUSION_CSV)
        pd.testing.assert_frame_equal(shipped, B.build().reset_index(drop=True), check_dtype=False, atol=1e-6)


class RandomForestTests(unittest.TestCase):
    def test_training_writes_artifacts_and_grouped_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, results = Path(tmp) / "rf.joblib", Path(tmp) / "eval.json"
            m = train(FUSION_CSV, model, results, provenance="test")
            self.assertTrue(model.is_file() and results.is_file())
            self.assertTrue(model.with_suffix(".meta.json").is_file())
            self.assertEqual(m["split"], "grouped_by_subject_id")
            self.assertGreaterEqual(m["grouped_cv_5_folds"]["n_folds"], 4)
            for key in ("accuracy", "emergency_recall", "false_alarm_rate"):
                self.assertTrue(0 <= m[key] <= 1)
            self.assertIn("rule_based_fallback", m["baselines"])
            self.assertEqual(json.loads(results.read_text())["split"], "grouped_by_subject_id")

    def test_shipped_model_is_used_by_decide(self):
        out = decide({"fall_prob": 0.95}, {"anomaly_score": 0.9}, {"immobile_sec": 100})
        self.assertEqual(out["method"], "random_forest")
        self.assertEqual(out["alert_level"], "EMERGENCY")
        self.assertIn("PROTOCOLE", out["provenance"])
        calm = decide({"fall_prob": 0.02}, {"anomaly_score": 0.05}, {"immobile_sec": 0})
        self.assertEqual(calm["alert_level"], "NORMAL")

    def test_fallback_when_no_model(self):
        out = decide({"fall_prob": 0.9}, {"anomaly_score": 0.1}, {"immobile_sec": 30}, model_path=Path("/nonexistent.joblib"))
        self.assertEqual((out["method"], out["alert_level"]), ("rule_based_fallback", "EMERGENCY"))
        with self.assertRaises(FileNotFoundError):
            decide({"fall_prob": 0.9}, {"anomaly_score": 0.1}, model_path=Path("/nonexistent.joblib"), allow_rule_fallback=False)

    def test_corrupted_model_is_retrained(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "rf.joblib"
            bad.write_bytes(b"not a pickle")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = load_model(bad)
            self.assertTrue(any("ré-entraînement" in str(w.message) for w in caught))
            self.assertEqual(len(model.predict(pd.DataFrame([[0.9, 0.5, 60]], columns=["fall_prob", "anomaly_score", "immobile_sec"]))), 1)


if __name__ == "__main__":
    unittest.main()
