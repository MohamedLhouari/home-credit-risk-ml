"""Exercise the same artifact handoff and dashboard that run in container CI."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from home_credit.config import Settings
from home_credit.dashboard.client import ServiceError, score
from home_credit.dashboard.scenarios import scenarios

from .local_api import local_server
from .serving_fixture import export


class DeliveryTests(unittest.TestCase):
    def test_isolated_export_and_dashboard(self) -> None:
        from . import check_services

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            export(root)
            with self.assertRaises(FileExistsError):
                export(root)
            settings = Settings(root / "data", root / "artifacts", 42, threads=1)
            with (
                local_server(settings) as port,
                patch.object(check_services, "load_settings", return_value=settings),
                patch("home_credit.config.load_settings", return_value=settings),
                patch.object(
                    check_services, "score", side_effect=lambda f: score(f, port)
                ),
                patch(
                    "home_credit.dashboard.client.score",
                    side_effect=lambda f: score(f, port),
                ),
            ):
                check_services.check()

    @patch("home_credit.dashboard.client.HTTPConnection")
    def test_dashboard_destination_is_restricted(self, connection) -> None:
        features = scenarios(Path("examples/application.json"))[
            "Reference profile"
        ].features
        with patch.dict(os.environ, HOME_CREDIT_API_HOST="other.example"):
            with self.assertRaises(ServiceError):
                score(features)
        connection.assert_not_called()
        connection.return_value.request.side_effect = TimeoutError
        with patch.dict(os.environ, HOME_CREDIT_API_HOST="api"):
            with self.assertRaises(ServiceError):
                score(features)
        connection.assert_called_once_with("api", 8000, timeout=60)
