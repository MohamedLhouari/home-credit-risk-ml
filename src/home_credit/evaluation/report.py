"""Offline HTML comparison based only on aggregate benchmark diagnostics."""

from html import escape
from typing import Any


def _curve(name: str, bins: list[dict[str, float]]) -> str:
    """Plot empirical event frequency against predicted risk with bin sizes."""
    points = []
    for group in bins:
        predicted, observed = group["predicted"], group["observed"]
        points.append(
            f'<circle cx="{30 + 200 * predicted:.3f}" cy="{225 - 200 * observed:.3f}" '
            f'r="4"><title>n={group["count"]:,}, predicted {predicted:.3f}, '
            f"observed {observed:.3f}</title></circle>"
        )
    return f"""
    <figure><figcaption>{escape(name)}</figcaption>
    <svg viewBox="0 0 260 264" role="img" aria-label="Reliability plot for {escape(name)}">
    <path d="M30 25 V225 H230" fill="none" stroke="#64748b"/>
    <path d="M30 225 L230 25" stroke="#64748b" stroke-dasharray="4 3"/>
    <g fill="#077b70">{"".join(points)}</g>
    <g font-size="12"><text x="15" y="238">0</text><text x="226" y="239">1</text>
    <text x="15" y="30">1</text><text x="96" y="254">Predicted</text>
    <text x="32" y="14">Observed</text></g></svg></figure>"""


def render_report(result: dict[str, Any]) -> str:
    """Render the common protocol, performance, paired ablation and calibration."""
    settings = result["protocol"]
    holdout = settings["partitions"]["-1"]
    full = result["cv"]["full"]
    reduced = result["cv"]["without_bb"]
    rows, sensitivity, plots = [], [], []
    for name, item in result["holdout"].items():
        label = escape(name)
        cv = full[name]
        mean, sd = cv["mean"]["roc_auc"], cv["std"]["roc_auc"]
        numbers = "".join(
            f"<td>{item['scores'][metric]:.5f}</td>"
            for metric in ("roc_auc", "pr_auc_ap", "precision", "recall", "f1", "brier")
        )
        rows.append(f"<tr><th>{label}</th><td>{mean:.5f} ± {sd:.5f}</td>{numbers}</tr>")
        other = reduced[name]["mean"]["roc_auc"]
        sensitivity.append(
            f"<tr><th>{label}</th><td>{mean:.6f}</td><td>{other:.6f}</td>"
            f"<td>{mean - other:+.6f}</td></tr>"
        )
        plots.append(_curve(name, item["reliability"]))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Home Credit | CPU benchmark</title>
<style>
body{{font:16px/1.5 system-ui;color:#172e42;margin:3rem auto;padding:0 4%;max-width:1120px}}
h1,h2{{line-height:1.2;letter-spacing:-.03em}}h2,strong{{color:#006963}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{padding:.6rem;text-align:right;white-space:nowrap;border-bottom:1px solid #d6e0e6}}
thead{{background:#edf4f6}}th:first-child{{text-align:left}}p{{max-width:85ch}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}}
figure{{margin:0;border:1px solid #d6e0e6;padding:1rem}}figcaption{{font-weight:600}}
</style><main><strong>HOME CREDIT / PHASE 4</strong><h1>CPU baseline comparison</h1>
<p>Fixed stratified validation · {holdout["n"]:,} applications · {holdout["positive"]:,}
positive labels · seed {settings["seed"]} · threshold {settings["threshold"]:.2f}.</p>
<h2>Full feature set</h2>
<p>CV is the mean and sample standard deviation over {settings["folds"]} development folds.
All other columns use the held-out labeled data. AP uses non-interpolated average precision.
Lower Brier scores indicate lower squared probability error.</p>
<div><table><thead><tr><th>Model</th><th>CV ROC-AUC</th><th>ROC-AUC</th><th>AP</th>
<th>Precision</th><th>Recall</th><th>F1</th><th>Brier</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<h2>Monthly bureau balance sensitivity</h2>
<p>Mean ROC-AUC on identical development folds. Positive differences favor inclusion.
Small differences alone cannot establish robustness under population shift.</p>
<div><table><thead><tr><th>Model</th><th>Full</th><th>Without BB</th><th>Full minus reduced</th>
</tr></thead><tbody>{"".join(sensitivity)}</tbody></table></div>
<h2>Holdout reliability</h2>
<p>Each dot represents a nonempty probability bin of width 0.1. Hover for its sample size.
The dashed line represents perfect calibration. Sparse bins can be unstable.</p>
<section>{"".join(plots)}</section>
<p>Educational benchmark only. No recalibration or threshold optimization was performed.
Independent validation and fairness review are essential before any operational use.</p>
</main></html>"""
