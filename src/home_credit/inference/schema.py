"""Strict Phase 3 feature contract. Every key is required, even when nullable."""

from math import isclose
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Share = Annotated[float, Field(ge=0, le=1)]
Amount = Annotated[float, Field(ge=0, le=3.4e38)]
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]
Months = Annotated[int, Field(ge=1, le=2**31 - 1)]
Days = Annotated[float, Field(gt=0, le=3.4e38)]
Ratio = Annotated[float, Field(ge=-3.4e38, le=3.4e38)]


class Features(BaseModel):
    """One already engineered application. Omit all identifiers and labels."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    NAME_CONTRACT_TYPE: Literal["Cash loans", "Revolving loans"]
    AMT_INCOME_TOTAL: Amount
    AMT_CREDIT: Amount
    AMT_ANNUITY: Amount | None
    AMT_GOODS_PRICE: Amount | None
    EXT_SOURCE_1: Share | None
    EXT_SOURCE_2: Share | None
    EXT_SOURCE_3: Share | None
    AMT_REQ_CREDIT_BUREAU_MON: Amount | None
    AMT_REQ_CREDIT_BUREAU_YEAR: Amount | None
    EMPLOYMENT_DAYS: Amount | None
    EMPLOYMENT_SENTINEL: Annotated[int, Field(ge=0, le=1)] | None
    REGISTRATION_DAYS: Amount | None
    PHONE_CHANGE_DAYS: Amount | None
    CREDIT_TO_INCOME: Amount | None
    ANNUITY_TO_INCOME: Amount | None
    ANNUITY_TO_CREDIT: Amount | None
    CREDIT_TO_GOODS: Amount | None
    EXT_MISSING_COUNT: Annotated[int, Field(ge=0, le=3)]
    BUREAU_RECENCY_DAYS: Days | None
    BUREAU_ACTIVE_SHARE: Share | None
    BUREAU_MAX_DPD: Amount | None
    BUREAU_MEAN_DEBT_RATIO: Ratio | None
    BUREAU_LOANS: Count
    BB_RECENCY_MONTHS: Months | None
    BB_DELINQUENT_SHARE: Share | None
    BB_WORST_BUCKET: Annotated[int, Field(ge=0, le=5)] | None
    BB_SNAPSHOTS: Count
    PREV_RECENCY_DAYS: Days | None
    PREV_APPROVAL_SHARE: Share | None
    PREV_REFUSAL_SHARE: Share | None
    PREV_MEAN_REQUESTED: Amount | None
    PREV_MEAN_GRANTED_RATIO: Ratio | None
    PREV_APPLICATIONS: Count
    PAY_RECENCY_DAYS: Days | None
    PAY_LATE_SHARE: Share | None
    PAY_MAX_LATE_DAYS: Amount | None
    PAY_MEAN_AMOUNT: Ratio | None
    PAY_RECORDS: Count
    POS_RECENCY_MONTHS: Months | None
    POS_LATE_SHARE: Share | None
    POS_MAX_DPD: Amount | None
    POS_SNAPSHOTS: Count
    CARD_RECENCY_MONTHS: Months | None
    CARD_LATE_SHARE: Share | None
    CARD_MAX_DPD: Amount | None
    CARD_MEAN_UTILIZATION: Ratio | None
    CARD_SNAPSHOTS: Count

    @model_validator(mode="after")
    def consistent_features(self) -> Self:
        """Check deterministic ratios, missingness and history counts before scoring."""
        if (self.EXT_SOURCE_1, self.EXT_SOURCE_2, self.EXT_SOURCE_3).count(
            None
        ) != self.EXT_MISSING_COUNT:
            raise ValueError("Inconsistent external score count")
        if self.EMPLOYMENT_SENTINEL == 1 and self.EMPLOYMENT_DAYS is not None:
            raise ValueError("Employment sentinel requires a null duration")
        for value, numerator, denominator in (
            (self.CREDIT_TO_INCOME, self.AMT_CREDIT, self.AMT_INCOME_TOTAL),
            (self.ANNUITY_TO_INCOME, self.AMT_ANNUITY, self.AMT_INCOME_TOTAL),
            (self.ANNUITY_TO_CREDIT, self.AMT_ANNUITY, self.AMT_CREDIT),
            (self.CREDIT_TO_GOODS, self.AMT_CREDIT, self.AMT_GOODS_PRICE),
        ):
            if not denominator or numerator is None:
                if value is not None:
                    raise ValueError("Undefined ratio must be null")
            elif value is None or not isclose(
                value, numerator / denominator, rel_tol=1e-5, abs_tol=1e-8
            ):
                raise ValueError("Inconsistent application ratio")
        for count, recency, stats in (
            (
                self.BUREAU_LOANS,
                self.BUREAU_RECENCY_DAYS,
                (
                    self.BUREAU_ACTIVE_SHARE,
                    self.BUREAU_MAX_DPD,
                    self.BUREAU_MEAN_DEBT_RATIO,
                ),
            ),
            (
                self.BB_SNAPSHOTS,
                self.BB_RECENCY_MONTHS,
                (self.BB_DELINQUENT_SHARE, self.BB_WORST_BUCKET),
            ),
            (
                self.PREV_APPLICATIONS,
                self.PREV_RECENCY_DAYS,
                (
                    self.PREV_APPROVAL_SHARE,
                    self.PREV_REFUSAL_SHARE,
                    self.PREV_MEAN_REQUESTED,
                    self.PREV_MEAN_GRANTED_RATIO,
                ),
            ),
            (
                self.PAY_RECORDS,
                self.PAY_RECENCY_DAYS,
                (self.PAY_LATE_SHARE, self.PAY_MAX_LATE_DAYS, self.PAY_MEAN_AMOUNT),
            ),
            (
                self.POS_SNAPSHOTS,
                self.POS_RECENCY_MONTHS,
                (self.POS_LATE_SHARE, self.POS_MAX_DPD),
            ),
            (
                self.CARD_SNAPSHOTS,
                self.CARD_RECENCY_MONTHS,
                (self.CARD_LATE_SHARE, self.CARD_MAX_DPD, self.CARD_MEAN_UTILIZATION),
            ),
        ):
            if (count == 0) != (recency is None) or (
                not count and any(v is not None for v in stats)
            ):
                raise ValueError("Inconsistent history count and statistics")
        return self
