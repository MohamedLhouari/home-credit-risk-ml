"""Offline checks for the synthetic demo and trusted report selection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from home_credit.api.contracts import ModelInfo
from home_credit.config import Settings
from home_credit.dashboard.client import ServiceError, evaluation, score
from home_credit.dashboard.scenarios import scenarios

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "application.json"


class DashboardTests(unittest.TestCase):
    def test_synthetic_histories_and_ratios(self) -> None:
        cases = scenarios(EXAMPLE)
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases["No bureau loans"].features.BUREAU_LOANS, 0)
        self.assertEqual(cases["Late payments"].features.PAY_LATE_SHARE, 0.25)
        for case in cases.values():
            record = case.adjust(100000, 400000, 20000, 200000)
            self.assertEqual(len(record.model_dump()), 48)
            self.assertFalse({"SK_ID_CURR", "TARGET"} & record.model_dump().keys())
            self.assertEqual(record.CREDIT_TO_INCOME, 4)
            self.assertEqual(record.ANNUITY_TO_INCOME, 0.2)
            self.assertEqual(record.ANNUITY_TO_CREDIT, 0.05)
            self.assertEqual(record.CREDIT_TO_GOODS, 2)
            self.assertEqual(case.features.AMT_CREDIT, 300000)
            with self.assertRaises(ValueError):
                case.adjust(0, 400000, 20000, 200000)

    @patch("home_credit.dashboard.client.HTTPConnection")
    def test_unavailable_invalid_or_rejected_requests(self, connection) -> None:
        record = scenarios(EXAMPLE)["Reference profile"].features
        client = connection.return_value
        response = client.getresponse.return_value
        response.read.return_value = b'{"detail":"sensitive-error"}'
        for status in (200, 422, 500):
            response.status = status
            with self.assertRaises(ServiceError) as error:
                score(record)
            self.assertNotIn("sensitive-error", str(error.exception))
        client.request.side_effect = TimeoutError
        with self.assertRaises(ServiceError):
            score(record)
        self.assertEqual(client.close.call_count, 4)

    def test_performance_requires_matching_model_and_valid_metrics(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(root / "data", root / "artifacts", 42)
            reports = settings.artifacts_dir / "reports"
            reports.mkdir(parents=True)
            active = ModelInfo(model="lightgbm", model_sha256="a" * 64)
            self.assertIsNone(evaluation(settings, active))
            inference = {
                "model": active.model,
                "model_sha256": active.model_sha256,
                "probability": "raw",
            }
            (reports / "inference.json").write_text(
                json.dumps(inference), encoding="utf-8"
            )
            fixture = dict.fromkeys(
                ["roc_auc", "pr_auc_ap", "brier", "precision", "recall", "f1"], 0.5
            )
            study = {
                "winner": active.model,
                "holdout_rows": 2,
                "models": {
                    active.model: {
                        "cv_roc_auc": 0.5,
                        "raw": fixture,
                        "calibrated": {"brier": 0.25},
                    }
                },
                "shap": {"example": "private"},
            }
            path = reports / "phase5.json"
            path.write_text(json.dumps(study), encoding="utf-8")
            report = evaluation(settings, active)
            self.assertEqual(report.holdout_rows, 2)
            self.assertNotIn("private", report.model_dump_json())
            stale = ModelInfo(model="lightgbm", model_sha256="b" * 64)
            self.assertIsNone(evaluation(settings, stale))
            fixture["recall"] = 2
            path.write_text(json.dumps(study), encoding="utf-8")
            self.assertIsNone(evaluation(settings, active))
            path.write_text("{", encoding="utf-8")
            self.assertIsNone(evaluation(settings, active))
