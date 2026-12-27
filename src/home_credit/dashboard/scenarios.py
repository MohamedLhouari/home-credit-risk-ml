"""Derive internally consistent, invented cases from the public API example."""

from dataclasses import dataclass
from pathlib import Path

from home_credit.inference.schema import Features


@dataclass(frozen=True, slots=True)
class Scenario:
    """Fixed synthetic history with four adjustable financial amounts."""

    description: str
    features: Features

    def adjust(self, income: int, credit: int, annuity: int, goods: int) -> Features:
        """Rebuild all dependent ratios before validating the complete API payload."""
        if min(income, credit, annuity, goods) <= 0:
            raise ValueError("Demo amounts must be positive")
        return Features.model_validate(
            self.features.model_dump()
            | {
                "AMT_INCOME_TOTAL": income,
                "AMT_CREDIT": credit,
                "AMT_ANNUITY": annuity,
                "AMT_GOODS_PRICE": goods,
                "CREDIT_TO_INCOME": credit / income,
                "ANNUITY_TO_INCOME": annuity / income,
                "ANNUITY_TO_CREDIT": annuity / credit,
                "CREDIT_TO_GOODS": credit / goods,
            }
        )


def scenarios(example: Path) -> dict[str, Scenario]:
    """Vary the invented credit history while keeping starting amounts comparable."""
    base = Features.model_validate_json(example.read_bytes())
    limited = Features.model_validate(
        base.model_dump()
        | {
            "BUREAU_LOANS": 0,
            "BUREAU_RECENCY_DAYS": None,
            "BUREAU_ACTIVE_SHARE": None,
            "BUREAU_MAX_DPD": None,
            "BUREAU_MEAN_DEBT_RATIO": None,
        }
    )
    late = Features.model_validate(
        base.model_dump()
        | {
            "PAY_RECORDS": 12,
            "PAY_LATE_SHARE": 0.25,
            "PAY_MAX_LATE_DAYS": 30,
            "PAY_RECENCY_DAYS": 20,
            "PAY_MEAN_AMOUNT": 8500,
        }
    )
    return {
        "Reference profile": Scenario("Two bureau loans, one still active.", base),
        "No bureau loans": Scenario("No bureau loans or repayment records.", limited),
        "Late payments": Scenario(
            "Three of twelve payments were late, by up to 30 days.", late
        ),
    }
