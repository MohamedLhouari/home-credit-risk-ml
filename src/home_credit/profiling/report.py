"""Build a self-contained, offline HTML report from aggregate statistics."""

from html import escape
from typing import Any


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Format escaped values and visualize percentages on a fixed 0–100% scale."""
    head = "".join(f"<th>{escape(title)}</th>" for title in headers)
    body = []
    for row in rows:
        cells = []
        for title, value in zip(headers, row, strict=True):
            if title.endswith(" (%)"):
                cells.append(
                    f'<td><meter min="0" max="100" value="{float(value)}"></meter> '
                    f"{float(value):.2f}%</td>"
                )
            else:
                cells.append(f"<td>{escape(value)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f"<div><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def render_report(report: dict[str, Any]) -> str:
    """Present train-only EDA and per-table quality checks without applicant rows."""
    train = report["training"]
    tables = report["tables"]
    refs = report["reference"]
    parts = [
        """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Home Credit | Data quality and exploration</title>
<style>
body{font:16px/1.5 system-ui;color:#172e42;margin:3rem auto;padding:0 4%;max-width:980px}
h1,h2{line-height:1.2;letter-spacing:-.03em}h2{margin-top:2rem;color:#006963}
div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.5rem;text-align:right;white-space:nowrap;border-bottom:1px solid #d6e0e6}
th{background:#edf4f6}td:first-child,th:first-child{text-align:left}
details{margin:.5rem 0}summary{cursor:pointer;font-weight:600;padding:.5rem;background:#edf4f6}
meter{width:7rem}strong{color:#006963}p{max-width:80ch}
</style><main><strong>HOME CREDIT / PHASE 2</strong><h1>Data quality and exploration</h1>
<p>Local data audit. Rates describe the observed training sample. They are neither
model predictions nor evidence of causal effects.</p>""",
        f"<h2>Training outcomes · {train['positive_rate']:.2%} positive</h2>",
        f"<p>{train['positive']:,} positive and {train['negative']:,} negative labels. "
        "Test applicants have no labels and are excluded from outcome analysis.</p>",
        _table(
            ["Contract", "Rows", "Positive", "Positive (%)"],
            [
                [
                    str(row["contract"] or "Missing"),
                    f"{row['rows']:,}",
                    f"{row['positive']:,}",
                    str(100 * row["positive_rate"]),
                ]
                for row in train["by_contract"]
            ],
        ),
        "<h2>Training distributions</h2><p>Quantiles exclude null values. "
        "Dates retain the original signed day offsets.</p>",
        _table(
            ["Variable", "Min", "P25", "Median", "P75", "P99", "Max"],
            [
                [name, *(f"{value:,.8g}" for value in stats.values())]
                for name, stats in train["distributions"].items()
            ],
        ),
        f"<p>Review before modeling · DAYS_EMPLOYED = 365243 in "
        f"{train['days_employed_365243']:,} rows, CODE_GENDER = XNA in "
        f"{train['gender_xna']:,} rows, AMT_CREDIT ≤ 0 in {train['nonpositive_credit']:,} rows. "
        "Values have been retained.</p>",
        "<h2>Source inventory</h2>",
        _table(
            ["Table", "Rows", "Fields", "CSV MiB", "Parquet MiB"],
            [
                [
                    name,
                    f"{info['rows']:,}",
                    str(len(info["columns"])),
                    f"{info['csv_bytes'] / 1024**2:.2f}",
                    f"{info['parquet_bytes'] / 1024**2:.2f}",
                ]
                for name, info in tables.items()
            ],
        ),
        f"<p>Reference files · {refs['dictionary_rows']:,} dictionary rows and "
        f"{refs['sample_submission_rows']:,} submission IDs matching test.</p>",
        "<h2>History coverage</h2><p>Counts refer to child rows. The parent of bureau "
        "and previous applications is the combined applicant ID set. Monthly bureau "
        "records reference bureau loans. Other histories use both loan and applicant IDs. "
        "Unmatched rows are retained for review. No matched previous loan has a "
        "conflicting applicant ID.</p>",
        _table(
            ["Child", "Unmatched parent", "Unmatched applicant (additional check)"],
            [
                [
                    name,
                    f"{link['unmatched_parent_rows']:,}",
                    f"{link['unmatched_applicant_rows']:,}"
                    if "unmatched_applicant_rows" in link
                    else "—",
                ]
                for name, link in report["relationships"].items()
            ],
        ),
        "<h2>Missingness by field</h2><p>Nulls only. Encoded values such as XNA "
        "are not counted as null.</p>",
    ]
    for name, info in tables.items():
        fields = sorted(info["columns"].items(), key=lambda item: -item[1]["missing"])
        parts.append(f"<details><summary>{escape(name)}</summary>")
        parts.append(
            _table(
                ["Field", "Type", "Nulls", "Missing (%)"],
                [
                    [
                        field,
                        stats["type"],
                        f"{stats['missing']:,}",
                        str(100 * stats["missing_rate"]),
                    ]
                    for field, stats in fields
                ],
            )
        )
        parts.append("</details>")
    return "\n".join([*parts, "</main></html>"])
