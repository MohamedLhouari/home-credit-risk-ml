"""One aggregate per history source. Eligibility is evaluated before grouping."""

from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class History:
    """The count column measures eligible source rows, including repeated events."""

    source: str
    count_column: str
    query: str


def prepare_history(db: duckdb.DuckDBPyConnection) -> None:
    """Map eligible bureau loans and exclude known undated or non-prior decisions."""
    db.execute("""
        CREATE TEMP VIEW prior_bureau AS
        SELECT SK_ID_BUREAU, SK_ID_CURR, DAYS_CREDIT, CREDIT_ACTIVE,
               CREDIT_DAY_OVERDUE, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT
        FROM bureau
        WHERE DAYS_CREDIT < 0 AND DAYS_CREDIT_UPDATE < 0
    """)
    db.execute("""
        CREATE TEMP TABLE excluded_loans AS
        SELECT SK_ID_PREV FROM previous_application
        WHERE DAYS_DECISION IS NULL OR DAYS_DECISION >= 0
    """)


# A missing previous loan does not invalidate a directly attributed, dated payment.
# The same rule is applied to POS and credit card snapshots.
HISTORIES = (
    History(
        "bureau",
        "BUREAU_LOANS",
        """
        SELECT SK_ID_CURR, count(*) AS BUREAU_LOANS,
               -max(DAYS_CREDIT) AS BUREAU_RECENCY_DAYS,
               avg((CREDIT_ACTIVE = 'Active')::DOUBLE) AS BUREAU_ACTIVE_SHARE,
               max(CREDIT_DAY_OVERDUE) AS BUREAU_MAX_DPD,
               avg(CASE WHEN AMT_CREDIT_SUM > 0 THEN AMT_CREDIT_SUM_DEBT / AMT_CREDIT_SUM END)
                   AS BUREAU_MEAN_DEBT_RATIO
        FROM prior_bureau GROUP BY SK_ID_CURR
    """,
    ),
    History(
        "bureau_balance",
        "BB_SNAPSHOTS",
        """
        SELECT SK_ID_CURR, count(*) AS BB_SNAPSHOTS,
               -max(MONTHS_BALANCE) AS BB_RECENCY_MONTHS,
               avg(CASE WHEN STATUS IN ('0','1','2','3','4','5')
                        THEN (STATUS <> '0')::DOUBLE END) AS BB_DELINQUENT_SHARE,
               max(CASE WHEN STATUS IN ('0','1','2','3','4','5')
                        THEN STATUS::INTEGER END) AS BB_WORST_BUCKET
        FROM bureau_balance JOIN prior_bureau USING (SK_ID_BUREAU)
        WHERE MONTHS_BALANCE < 0 GROUP BY SK_ID_CURR
    """,
    ),
    History(
        "previous_application",
        "PREV_APPLICATIONS",
        """
        SELECT SK_ID_CURR, count(*) AS PREV_APPLICATIONS,
               -max(DAYS_DECISION) AS PREV_RECENCY_DAYS,
               avg((NAME_CONTRACT_STATUS = 'Approved')::DOUBLE) AS PREV_APPROVAL_SHARE,
               avg((NAME_CONTRACT_STATUS = 'Refused')::DOUBLE) AS PREV_REFUSAL_SHARE,
               avg(AMT_APPLICATION) AS PREV_MEAN_REQUESTED,
               avg(CASE WHEN AMT_APPLICATION > 0 AND NAME_CONTRACT_STATUS = 'Approved'
                        THEN AMT_CREDIT / AMT_APPLICATION END) AS PREV_MEAN_GRANTED_RATIO
        FROM previous_application WHERE DAYS_DECISION < 0 GROUP BY SK_ID_CURR
    """,
    ),
    History(
        "installments_payments",
        "PAY_RECORDS",
        """
        SELECT SK_ID_CURR, count(*) AS PAY_RECORDS,
               -max(DAYS_ENTRY_PAYMENT) AS PAY_RECENCY_DAYS,
               avg((DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT)::DOUBLE) AS PAY_LATE_SHARE,
               max(greatest(0, DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT)) AS PAY_MAX_LATE_DAYS,
               avg(AMT_PAYMENT) AS PAY_MEAN_AMOUNT
        FROM installments_payments ANTI JOIN excluded_loans USING (SK_ID_PREV)
        WHERE DAYS_INSTALMENT < 0 AND DAYS_ENTRY_PAYMENT < 0 GROUP BY SK_ID_CURR
    """,
    ),
    History(
        "POS_CASH_balance",
        "POS_SNAPSHOTS",
        """
        SELECT SK_ID_CURR, count(*) AS POS_SNAPSHOTS,
               -max(MONTHS_BALANCE) AS POS_RECENCY_MONTHS,
               avg((SK_DPD > 0)::DOUBLE) AS POS_LATE_SHARE, max(SK_DPD) AS POS_MAX_DPD
        FROM POS_CASH_balance ANTI JOIN excluded_loans USING (SK_ID_PREV)
        WHERE MONTHS_BALANCE < 0 GROUP BY SK_ID_CURR
    """,
    ),
    History(
        "credit_card_balance",
        "CARD_SNAPSHOTS",
        """
        SELECT SK_ID_CURR, count(*) AS CARD_SNAPSHOTS,
               -max(MONTHS_BALANCE) AS CARD_RECENCY_MONTHS,
               avg((SK_DPD > 0)::DOUBLE) AS CARD_LATE_SHARE, max(SK_DPD) AS CARD_MAX_DPD,
               avg(CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0
                        THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END) AS CARD_MEAN_UTILIZATION
        FROM credit_card_balance ANTI JOIN excluded_loans USING (SK_ID_PREV)
        WHERE MONTHS_BALANCE < 0 GROUP BY SK_ID_CURR
    """,
    ),
)
