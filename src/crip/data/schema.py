"""Home Credit Default Risk table schema, relations and known data-quality hazards."""
from __future__ import annotations

from dataclasses import dataclass

ID = "SK_ID_CURR"
TARGET = "TARGET"
BUREAU_ID = "SK_ID_BUREAU"
PREV_ID = "SK_ID_PREV"
MONTHS_BALANCE = "MONTHS_BALANCE"
SPECIAL_DAYS = 365243  # sentinel used where a date is "missing/infinite" in Home Credit
SYNTHETIC_ONLY_COLUMNS = {"APP_MONTH"}

APPLICATION_TRAIN = "application_train"
APPLICATION_TEST = "application_test"
BUREAU = "bureau"
BUREAU_BALANCE = "bureau_balance"
PREVIOUS_APPLICATION = "previous_application"
POS_CASH_BALANCE = "POS_CASH_balance"
CREDIT_CARD_BALANCE = "credit_card_balance"
INSTALLMENTS_PAYMENTS = "installments_payments"

ALL_TABLES = [
    APPLICATION_TRAIN,
    APPLICATION_TEST,
    BUREAU,
    BUREAU_BALANCE,
    PREVIOUS_APPLICATION,
    POS_CASH_BALANCE,
    CREDIT_CARD_BALANCE,
    INSTALLMENTS_PAYMENTS,
]


@dataclass(frozen=True)
class TableSpec:
    name: str
    key: str | None  # unique key of the table, if any
    required_columns: tuple[str, ...]
    foreign_keys: tuple[tuple[str, str], ...] = ()  # (column, parent table)
    months_column: bool = False  # monthly snapshot table -> point-in-time filter applies


TABLE_SPECS: dict[str, TableSpec] = {
    APPLICATION_TRAIN: TableSpec(
        APPLICATION_TRAIN, ID, (ID, TARGET, "NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
                               "DAYS_BIRTH", "CODE_GENDER", "EXT_SOURCE_2", "EXT_SOURCE_3")),
    APPLICATION_TEST: TableSpec(
        APPLICATION_TEST, ID, (ID, "NAME_CONTRACT_TYPE", "AMT_INCOME_TOTAL", "AMT_CREDIT", "DAYS_BIRTH",
                               "CODE_GENDER", "EXT_SOURCE_2", "EXT_SOURCE_3")),
    BUREAU: TableSpec(
        BUREAU, BUREAU_ID,
        (BUREAU_ID, ID, "CREDIT_ACTIVE", "CREDIT_TYPE", "DAYS_CREDIT", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
         "CREDIT_DAY_OVERDUE", "AMT_CREDIT_MAX_OVERDUE", "AMT_CREDIT_SUM_OVERDUE", "AMT_ANNUITY", "DAYS_CREDIT_UPDATE"),
        ((ID, APPLICATION_TRAIN),)),
    BUREAU_BALANCE: TableSpec(
        BUREAU_BALANCE, None, (BUREAU_ID, MONTHS_BALANCE, "STATUS"),
        ((BUREAU_ID, BUREAU),), months_column=True),
    PREVIOUS_APPLICATION: TableSpec(
        PREVIOUS_APPLICATION, PREV_ID,
        (PREV_ID, ID, "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION",
         "NAME_CONTRACT_TYPE", "CNT_PAYMENT", "AMT_ANNUITY", "NFLAG_INSURED_ON_APPROVAL", "NAME_CLIENT_TYPE"), ((ID, APPLICATION_TRAIN),)),
    POS_CASH_BALANCE: TableSpec(
        POS_CASH_BALANCE, None,
        (PREV_ID, ID, MONTHS_BALANCE, "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS",
         "SK_DPD", "SK_DPD_DEF"), ((PREV_ID, PREVIOUS_APPLICATION), (ID, APPLICATION_TRAIN)), months_column=True),
    CREDIT_CARD_BALANCE: TableSpec(
        CREDIT_CARD_BALANCE, None,
        (PREV_ID, ID, MONTHS_BALANCE, "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT",
         "SK_DPD", "NAME_CONTRACT_STATUS", "AMT_DRAWINGS_ATM_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_CURRENT"), ((PREV_ID, PREVIOUS_APPLICATION), (ID, APPLICATION_TRAIN)),
        months_column=True),
    INSTALLMENTS_PAYMENTS: TableSpec(
        INSTALLMENTS_PAYMENTS, None,
        (PREV_ID, ID, "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT",
         "AMT_PAYMENT"), ((PREV_ID, PREVIOUS_APPLICATION), (ID, APPLICATION_TRAIN)), months_column=False),
}

# Columns where 365243 means "not applicable / never" and must be converted to NaN plus a flag.
SPECIAL_DAYS_COLUMNS: dict[str, tuple[str, ...]] = {
    APPLICATION_TRAIN: ("DAYS_EMPLOYED",),
    APPLICATION_TEST: ("DAYS_EMPLOYED",),
    PREVIOUS_APPLICATION: ("DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE",
                           "DAYS_TERMINATION"),
}

# Domain sentinel values that are syntactically valid but require cleaning before modelling.
SENTINEL_GENDER = "XNA"
BUREAU_BALANCE_STATUSES = ("0", "1", "2", "3", "4", "5", "C", "X")
