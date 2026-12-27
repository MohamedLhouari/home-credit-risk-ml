"""Check the real submission path and HTTP API with a small synthetic tree model."""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from home_credit.dashboard.client import ServiceError, score
from home_credit.inference.scoring import COLUMNS, load_predictor
from home_credit.phase6 import run

from .local_api import local_server, request
from .serving_fixture import ServingFixture


class InferenceWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.fixture = ServingFixture(Path(folder.name))
        self.settings = self.fixture.settings
        self.records = self.fixture.records
        self.expected = self.fixture.expected
        self.assertNotEqual(*self.expected)

    def test_exact_csv_order_and_chunk_independence(self) -> None:
        result = run(self.settings, chunk_size=1)
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result, run(self.settings, chunk_size=10))
        with self.fixture.submission.open(newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        self.assertEqual(rows[0], ["SK_ID_CURR", "TARGET"])
        self.assertEqual([row[0] for row in rows[1:]], ["72", "71"])
        self.assertEqual([float(row[1]) for row in rows[1:]], self.expected[::-1])

    def test_wrong_test_population_or_schema_is_rejected(self) -> None:
        for frame in (
            self.fixture.test.assign(TARGET=1),
            self.fixture.test.assign(SK_ID_CURR=[71, 71]),
            self.fixture.test.assign(SK_ID_CURR=[71, 1]),
            self.fixture.test.assign(SK_ID_CURR=[71, 73]),
            self.fixture.test.assign(PAY_LATE_SHARE=0.25),
        ):
            self.fixture.write_test(frame)
            with self.assertRaises(ValueError):
                run(self.settings)
            self.assertFalse(self.fixture.submission.exists())

    def test_mismatched_model_report_is_rejected(self) -> None:
        self.fixture.report.write_text(
            json.dumps(
                {
                    "winner": "lightgbm",
                    "models": {"lightgbm": {"params": {"n_estimators": 99}}},
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            load_predictor(self.settings)

    def test_streamlit_with_synthetic_api_and_disconnect(self) -> None:
        from streamlit.testing.v1 import AppTest

        script = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
        with (
            local_server(self.settings) as port,
            patch("home_credit.config.load_settings", return_value=self.settings),
            patch(
                "home_credit.dashboard.client.score",
                side_effect=lambda f: score(f, port),
            ) as client,
        ):
            app = AppTest.from_file(str(script), default_timeout=45).run()
            self.assertFalse(app.exception)
            self.assertIn(
                f"{self.expected[0]:.2%}", "".join(h.value for h in app.get("html"))
            )
            self.assertFalse(app.metric)
            app.selectbox[0].select("Late payments").run()
            app.slider[1].set_value(460000).run()
            prepared = json.loads(app.json[0].value)
            self.assertEqual(prepared["PAY_RECORDS"], 12)
            self.assertAlmostEqual(prepared["CREDIT_TO_INCOME"], 460000 / 150000)
            app.button[0].click().run()
            self.assertEqual(app.slider[1].value, 300000)
            client.side_effect = ServiceError("Disconnected")
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.warning[0].value, "Disconnected")
            self.assertFalse(any("Raw probability" in h.value for h in app.get("html")))

    def test_explanation_reconstructs_prediction(self) -> None:
        with local_server(self.settings) as port:
            for record, expected in zip(self.records, self.expected, strict=True):
                status, result = request(port, "/explain", record)
                self.assertEqual(status, 200)
                self.assertEqual(result["probability"], expected)
                total = result["base_log_odds"] + sum(result["contributions"].values())
                self.assertAlmostEqual(1 / (1 + math.exp(-total)), expected, delta=1e-5)
            self.assertEqual(
                request(port, "/explain", self.records[0] | {"TARGET": 1})[0], 422
            )

    def test_http_and_direct_scores_agree(self) -> None:
        with local_server(self.settings) as port:
            self.assertEqual(request(port, "/health"), (200, {"status": "ready"}))
            status, info = request(port, "/model")
            self.assertEqual(status, 200)
            self.assertEqual(info["features"], list(COLUMNS))
            self.assertEqual(request(port, "/openapi.json")[0], 200)
            for record, expected in zip(self.records, self.expected, strict=True):
                status, body = request(port, "/predict", record)
                self.assertEqual(status, 200)
                self.assertEqual(body["probability"], expected)
                self.assertEqual(body["probability_type"], "raw")
                self.assertEqual(body["model_sha256"], info["model_sha256"])
            status, body = request(port, "/predict/batch", self.records[::-1])
            self.assertEqual(status, 200)
            self.assertEqual(body["probabilities"], self.expected[::-1])
            for bad in ([], self.records * 65, [self.records[0], {"TARGET": 1}]):
                self.assertEqual(request(port, "/predict/batch", bad)[0], 422)
            for field in ("SK_ID_CURR", "TARGET", "EXT_SOURCE_2"):
                status, body = request(
                    port, "/predict", self.records[0] | {field: "private-input"}
                )
                self.assertEqual(status, 422)
                self.assertNotIn("private-input", json.dumps(body))
