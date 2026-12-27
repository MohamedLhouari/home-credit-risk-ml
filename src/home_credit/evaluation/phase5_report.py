"""Offline comparisons and anonymous SHAP summaries."""

from html import escape
from typing import Any


def _bars(values: dict[str, float]) -> str:
    """Scale bars by magnitude while retaining signs in the numeric labels."""
    scale = max(map(abs, values.values())) or 1
    rows = []
    for name, value in list(values.items())[:10]:
        color = "#09796a" if value >= 0 else "#bd532f"
        rows.append(
            f'<tr><th>{escape(name)}</th><td><span style="width:{abs(value) * 100 / scale:.3f}%;'
            f'background:{color}"></span></td><td>{value:.5f}</td></tr>'
        )
    return '<table class="bars"><tbody>' + "".join(rows) + "</tbody></table>"


def render(result: dict[str, Any]) -> str:
    """Summarize CV selection, holdout operating points and model explanations."""
    selection, metrics, bins = [], [], []
    for family, item in result["models"].items():
        name = escape(family)
        selection.append(
            f"<tr><th>{name}</th><td>{item['baseline_cv_roc_auc']:.6f}</td>"
            f"<td>{item['cv_roc_auc']:.6f}</td><td>{item['trial']}</td></tr>"
        )
        for stage in ("raw", "calibrated", "adjusted"):
            threshold = item["threshold"] if stage == "adjusted" else 0.5
            cells = "".join(
                f"<td>{item[stage][key]:.5f}</td>"
                for key in (
                    "roc_auc",
                    "pr_auc_ap",
                    "precision",
                    "recall",
                    "f1",
                    "brier",
                )
            )
            metrics.append(
                f"<tr><th>{name} / {stage}</th><td>{threshold:.5f}</td>{cells}</tr>"
            )
        for stage, groups in item["reliability"].items():
            for group in groups:
                bins.append(
                    f"<tr><th>{name} / {stage}</th><td>{group['bin'] / 10:.1f}–"
                    f"{(group['bin'] + 1) / 10:.1f}</td><td>{group['count']:,}</td>"
                    f"<td>{group['predicted']:.2%}</td><td>{group['observed']:.2%}</td></tr>"
                )
    shap = result["shap"]
    example = shap["example"]
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Home Credit | Tuning and calibration</title>
<style>
body{{font:16px/1.5 system-ui;color:#172e42;margin:3rem auto;padding:0 4%;max-width:1120px}}
h1,h2{{line-height:1.2;letter-spacing:-.03em}}h2,strong{{color:#006963}}
div,details{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{padding:.5rem;text-align:right;white-space:nowrap;border-bottom:1px solid #d6e0e6}}
thead{{background:#edf4f6}}th:first-child{{text-align:left}}p{{max-width:86ch}}
span{{display:block;height:.75rem}}.bars td:first-of-type{{width:50%}}
summary{{cursor:pointer;font-weight:600;margin:1rem 0}}
</style><main><strong>HOME CREDIT / PHASE 5</strong><h1>Tuning and calibration</h1>
<p>Selected by mean three-fold ROC-AUC · <strong>{escape(result["winner"])}</strong>.
Both searches include the original baseline as trial zero.</p>
<div><table><thead><tr><th>Family</th><th>Baseline CV</th><th>Best CV</th><th>Trial</th></tr></thead>
<tbody>{"".join(selection)}</tbody></table></div>
<h2>Reserved validation · {result["holdout_rows"]:,} applications</h2>
<p>Raw and calibrated probabilities use 0.50. Adjusted rows use calibrated probabilities
with a cutoff chosen for F1 on development out-of-fold predictions. This is an illustrative
trade-off. The same holdout was inspected during Phase 4.</p>
<div><table><thead><tr><th>Pipeline</th><th>Cutoff</th><th>ROC-AUC</th><th>AP</th>
<th>Precision</th><th>Recall</th><th>F1</th><th>Brier ↓</th></tr></thead>
<tbody>{"".join(metrics)}</tbody></table></div>
<details><summary>Calibration by nonempty probability bin</summary><table><thead>
<tr><th>Pipeline</th><th>Bin</th><th>Rows</th><th>Predicted</th><th>Observed</th></tr></thead>
<tbody>{"".join(bins)}</tbody></table></details>
<h2>Mean absolute TreeSHAP contributions</h2>
<p>Largest effects across {shap["sample_size"]:,} randomly sampled validation rows.
Units are raw model log odds before calibration. These associations do not establish causes.</p>
<div>{_bars(shap["mean_absolute_shap"])}</div>
<h2>One sampled application</h2><p>Base log odds {example["base_log_odds"]:.4f}.
Raw model probability {example["raw_probability"]:.2%}. Positive contributions increase the
raw score and negative contributions decrease it. The table shows up to ten effects.
Reconstruction uses every effect.</p>
<div>{_bars(example["contributions"])}</div><p>Educational use only. Independent validation,
fairness review and operational safeguards are required for real credit decisions.</p></main></html>"""
