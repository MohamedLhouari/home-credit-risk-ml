"""Check the running stack from the dashboard container using only invented input."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from home_credit.config import load_settings
from home_credit.dashboard.client import score
from home_credit.inference.schema import Features


def check() -> None:
    """Fail if the dashboard sees a stale model, missing report or unusable API."""
    settings = load_settings(Path("configs/default.toml"))
    report = settings.artifacts_dir / "reports" / "inference.json"
    expected = json.loads(report.read_text(encoding="utf-8"))
    example = Features.model_validate_json(
        Path("examples/application.json").read_bytes()
    )
    result = score(example)
    if result.model_sha256 != expected["model_sha256"]:
        raise RuntimeError("The API and dashboard reports refer to different models")
    script = Path("dashboard/app.py").resolve(strict=True)
    app = AppTest.from_file(str(script), default_timeout=60).run()
    html = "".join(element.value for element in app.get("html"))
    if app.exception or app.warning or f"{result.probability:.2%}" not in html:
        raise RuntimeError("Dashboard failed to display the API result")
    print("Dashboard and API agree on the synthetic request and model digest.")


if __name__ == "__main__":
    check()
