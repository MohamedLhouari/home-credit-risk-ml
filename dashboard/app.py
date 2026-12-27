"""Run from the repository root with python -m streamlit run dashboard/app.py."""

from html import escape
from pathlib import Path

import streamlit as st

from home_credit.api.contracts import Explanation
from home_credit.config import load_settings
from home_credit.dashboard.client import ServiceError, evaluation, score
from home_credit.dashboard.scenarios import scenarios
from home_credit.inference.schema import Features

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "EXT_SOURCE_1": "External score 1",
    "EXT_SOURCE_2": "External score 2",
    "EXT_SOURCE_3": "External score 3",
    "PREV_MEAN_GRANTED_RATIO": "Mean prior grant ratio",
    "BUREAU_RECENCY_DAYS": "Days since bureau loan",
    "PAY_LATE_SHARE": "Share of late payments",
    "AMT_ANNUITY": "Loan annuity",
    "AMT_INCOME_TOTAL": "Income",
    "AMT_CREDIT": "Credit amount",
    "AMT_GOODS_PRICE": "Goods price",
}
CONTROLS = (
    ("Income", "AMT_INCOME_TOTAL", 50_000, 500_000, 5_000),
    ("Credit amount", "AMT_CREDIT", 100_000, 1_000_000, 10_000),
    ("Loan annuity", "AMT_ANNUITY", 5_000, 60_000, 1_000),
    ("Goods price", "AMT_GOODS_PRICE", 50_000, 900_000, 10_000),
)


def reset_amounts() -> None:
    """Restore the shared starting amounts without changing the selected history."""
    for _, key, *_ in CONTROLS:
        st.session_state.pop(key, None)


def controls() -> Features:
    """Only offer bounded changes to the three public synthetic cases."""
    cases = scenarios(ROOT / "examples" / "application.json")
    name = st.selectbox("Synthetic profile", list(cases))
    case = cases[name]
    st.caption(case.description)
    amounts = [
        st.slider(label, low, high, int(getattr(case.features, key)), step, key=key)
        for label, key, low, high, step in CONTROLS
    ]
    st.button("Reset amounts", on_click=reset_amounts, width="stretch")
    st.caption(
        "Use fictional amounts in the same currency units. All other fields stay fixed within a profile."
    )
    return case.adjust(*amounts)


def chart(result: Explanation) -> None:
    """Show up to six largest nonzero terms on one symmetric log-odds scale."""
    ordered = sorted(result.contributions.items(), key=lambda pair: -abs(pair[1]))
    peak = abs(ordered[0][1])
    if not peak:
        st.info("All contributions are zero for this profile.")
        return
    rows = []
    for key, value in ordered[:6]:
        if not value:
            continue
        label = LABELS.get(key, key.replace("_", " ").capitalize())
        direction = "up" if value > 0 else "down"
        width = 50 * abs(value) / peak
        rows.append(f"""
            <div class="hc-row hc-{direction}">
              <span title="{escape(key)}">{escape(label)}</span>
              <div class="hc-axis"><i style="width:{width:.2f}%"></i></div>
              <strong>{value:+.3f}</strong>
            </div>""")
    st.html(
        """
        <div class="hc-chart-title"><b>Top SHAP contributions</b>
          <div class="hc-key"><span class="hc-down">← Lower score</span>
            <span class="hc-up">Higher score →</span></div>
        </div>"""
        + "".join(rows)
    )
    st.caption(
        "Signed effects on log odds. The bars explain this prediction and do not establish cause and effect."
    )


def render_result(features: Features, result: Explanation) -> None:
    """Distinguish model output from the two descriptive financial ratios."""
    family = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}[result.model]
    st.html(f"""
        <div class="hc-score">
          <section><small>Raw probability</small><strong>{result.probability:.2%}</strong></section>
          <section><small>Credit / income</small><strong>{features.CREDIT_TO_INCOME:.2f}×</strong></section>
          <section><small>Annuity / income</small><strong>{features.ANNUITY_TO_INCOME:.1%}</strong></section>
        </div>""")
    st.caption(
        f"{family} · {result.model_sha256[:12]} · Estimated probability of payment difficulties (TARGET = 1)."
    )
    with st.container(border=True):
        chart(result)
    with st.expander("How the score is calculated"):
        st.write(
            f"Start at {result.base_log_odds:.4f} log odds, add all contributions "
            f"({sum(result.contributions.values()):+.4f}), then apply the sigmoid. "
            "These terms are not percentage points. Missing values can also contribute."
        )
        st.dataframe(
            [
                {"Model feature": key, "SHAP (log odds)": val}
                for key, val in result.contributions.items()
            ],
            hide_index=True,
            height=260,
        )


def show_evaluation(result: Explanation | None) -> None:
    """Show only measured validation results for the current model."""
    st.subheader("Fixed validation split")
    report = (
        evaluation(load_settings(ROOT / "configs" / "default.toml"), result)
        if result
        else None
    )
    if report is None:
        st.info(
            "Metrics unavailable. Connect the API and check the matching Phase 5 and 6 reports."
        )
    else:
        metrics = report.raw
        st.write(
            f"{report.holdout_rows:,} held-out applications · Raw probabilities · "
            f"Development CV ROC-AUC {report.cv_roc_auc:.4f}"
        )
        for group in (
            (
                ("ROC-AUC", metrics.roc_auc),
                ("PR-AUC (AP)", metrics.pr_auc_ap),
                ("Brier score", metrics.brier),
            ),
            (
                ("Precision", metrics.precision),
                ("Recall", metrics.recall),
                ("F1", metrics.f1),
            ),
        ):
            for column, (label, value) in zip(st.columns(3), group, strict=True):
                column.metric(label, f"{value:.4f}", border=True)
        st.write(
            f"At a diagnostic threshold of 0.50, recall is {metrics.recall:.1%}. "
            "ROC-AUC measures ranking across thresholds. It does not show how many "
            "positive cases a particular threshold will miss."
        )
        st.caption(
            f"Brier score measures probability error. Lower is better. Raw {metrics.brier:.8f} "
            f"· Sigmoid calibration {report.calibrated_brier:.8f}. "
            "The API serves raw scores. The validation split was inspected in earlier experiments."
        )
    st.subheader("Limits and fairness")
    st.write(
        "Synthetic cases can combine unusual amounts and histories. External scores and "
        "missing histories may reflect unequal access to credit. A local explanation cannot "
        "establish fairness. Independent validation, subgroup error and calibration checks, "
        "and drift monitoring are necessary before considering real use."
    )


def main() -> None:
    """Refresh the score on each interaction. Never retain a previous API result."""
    st.set_page_config(page_title="Home Credit · Risk explorer", layout="wide")
    st.html(ROOT / "dashboard" / "style.css")
    st.html("""
        <div class="hc-head">
          <div class="hc-top">
            <div class="hc-brand"><span class="hc-mark"><i></i><i></i><i></i></span>Home Credit</div>
            <span class="hc-badge">Synthetic demo</span>
          </div>
          <h1>Credit risk explorer</h1>
          <div class="hc-sub">Explore how a fitted model responds to changes in a fictional application.</div>
        </div>""")
    simulator, validation = st.tabs(["Simulator", "Model evaluation"])
    result = None
    with simulator:
        left, right = st.columns([1, 1.8], gap="medium")
        with left, st.container(border=True):
            features = controls()
        with right:
            try:
                with st.spinner("Calculating the score and contributions…"):
                    result = score(features)
            except ServiceError as exc:
                st.warning(str(exc))
                st.code(
                    "python -m uvicorn home_credit.api.app:create_app --factory --host 127.0.0.1 --port 8000"
                )
                st.button("Retry connection")
            else:
                render_result(features, result)
            with st.expander("Inspect the 48 synthetic inputs"):
                st.json(features.model_dump())
    with validation:
        show_evaluation(result)
    st.caption(
        "Educational use only · Never enter personal data or use this demo for lending decisions."
    )


if __name__ == "__main__":
    main()
