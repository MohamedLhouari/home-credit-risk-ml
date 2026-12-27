"""Test the inference boundary and the submission checks with invented data."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from pydantic import ValidationError

from home_credit.inference.schema import Features
from home_credit.inference.scoring import Predictor
from home_credit.inference.submission import template_ids, write_submission

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "application.json"


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.example = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_strict_features(self) -> None:
        self.assertEqual(len(Features.model_validate(self.example).model_dump()), 48)
        for override in (
            {"SK_ID_CURR": 23},
            {"TARGET": 1},
            {"AMT_CREDIT": "300000"},
            {"BB_SNAPSHOTS": True},
            {"PAY_RECORDS": -1},
            {"EXT_SOURCE_1": float("inf")},
            {"EXT_SOURCE_2": float("nan")},
            {"AMT_CREDIT": 1e40},
            {"CREDIT_TO_INCOME": 3.0},
            {"PAY_LATE_SHARE": 0.1},
            {"EXT_MISSING_COUNT": 0},
            {"EMPLOYMENT_SENTINEL": 1},
        ):
            with self.subTest(override=override), self.assertRaises(ValidationError):
                Features.model_validate(self.example | override)

    def test_null_does_not_mean_omitted(self) -> None:
        self.example.pop("EXT_SOURCE_3")
        with self.assertRaises(ValidationError):
            Features.model_validate(self.example)

    def test_bad_output_cannot_be_published(self) -> None:
        record = Features.model_validate(self.example)
        model = Predictor("lightgbm", "synthetic", Mock())
        for value in (np.nan, np.inf, -0.1, 1.1):
            model.pipeline.predict_proba.return_value = np.array([[0, value]])
            with self.assertRaises(RuntimeError):
                model.predict([record])

    def test_template_integrity(self) -> None:
        with TemporaryDirectory() as folder:
            template = Path(folder) / "template.csv"
            for content in (
                "TARGET,SK_ID_CURR\n0,1\n",
                "SK_ID_CURR,TARGET\n",
                "SK_ID_CURR,TARGET\n1,0\n1,0\n",
                "SK_ID_CURR,TARGET\n0,0\n",
            ):
                template.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    template_ids(template)

    def test_failed_checks_preserve_previous_submission(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "submission.csv"
            path.write_bytes(b"previous")
            for predictions in ({2: 0.4}, {1: float("nan")}, {1: 1.1}):
                with self.assertRaises(ValueError):
                    write_submission(path, [1], predictions)
                self.assertEqual(path.read_bytes(), b"previous")
