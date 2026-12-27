"""Build the local submission without uploading predictions or retraining."""

import argparse
import json
from pathlib import Path

from home_credit.config import Settings, load_settings
from home_credit.inference.scoring import load_predictor
from home_credit.inference.submission import generate


def run(settings: Settings, chunk_size: int = 2048) -> dict[str, str | int | float]:
    """Score the Phase 3 test matrix with the Phase 5 CV winner."""
    report = generate(settings, load_predictor(settings), chunk_size)
    summary = settings.artifacts_dir / "reports" / "inference.json"
    temp = summary.with_suffix(".tmp")
    temp.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(summary)
    return report


def main() -> None:
    """Produce a local Kaggle submission and aggregate diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()
    settings = load_settings(args.config)
    print(run(settings, args.chunk_size))
    print(settings.artifacts_dir / "predictions" / "submission.csv")


if __name__ == "__main__":
    main()
