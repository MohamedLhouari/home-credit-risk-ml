"""Bounded, reproducible TreeSHAP explanations on raw log odds."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.pipeline import Pipeline


def explain(
    pipeline: Pipeline,
    x: pd.DataFrame,
    seed: int,
    limit: int = 512,
    *,
    native: bool = False,
) -> dict[str, Any]:
    """Report global importance and one anonymous local explanation without input values."""
    import xgboost as xgb

    sample = x.sample(n=min(limit, len(x)), random_state=seed)
    prep = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    transformed = prep.transform(sample)
    names = [str(n).split("__", 1)[-1] for n in prep.get_feature_names_out()]
    if native or isinstance(classifier, xgb.XGBClassifier):
        # Native TreeSHAP avoids parsing the full tree ensemble on each API call.
        if isinstance(classifier, xgb.XGBClassifier):
            raw = classifier.get_booster().predict(
                xgb.DMatrix(transformed, nthread=1), pred_contribs=True
            )
        else:
            raw = classifier.booster_.predict(
                transformed, pred_contrib=True, num_threads=1
            )
        values = np.asarray(raw[:, :-1], dtype=float)
        base = np.asarray(raw[:, -1], dtype=float)
    else:
        import shap

        explanation = shap.TreeExplainer(classifier, model_output="raw")(transformed)
        values = np.asarray(explanation.values, dtype=float)
        base = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    if values.shape != (len(sample), len(names)) or len(base) != len(sample):
        raise ValueError("Unexpected binary SHAP dimensions")
    probability = pipeline.predict_proba(sample)[:, 1]
    reconstructed = expit(base + values.sum(axis=1))
    error = float(np.max(np.abs(reconstructed - probability)))
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError("TreeSHAP failed the raw probability reconstruction check")

    def ranked(weights: np.ndarray) -> dict[str, float]:
        order = np.argsort(-np.abs(weights), kind="stable")
        return {names[i]: float(weights[i]) for i in order}

    return {
        "sample_size": len(sample),
        "max_probability_error": error,
        "mean_absolute_shap": ranked(np.mean(np.abs(values), axis=0)),
        "example": {
            "base_log_odds": float(base[0]),
            "raw_probability": float(probability[0]),
            "contributions": ranked(values[0]),
        },
    }
