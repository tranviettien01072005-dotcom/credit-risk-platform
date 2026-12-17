"""Data quality audit of the Home Credit tables: schema, keys, integrity, missingness, sentinels, target."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from crip.config import Settings
from crip.data import schema as S


def _check(cid: str, table: str, check: str, status: str, detail: str) -> dict[str, str]:
    return {"id": cid, "table": table, "check": check, "status": status, "detail": detail}


def run_audit(tables: dict[str, pd.DataFrame], settings: Settings, source: str = "unknown") -> dict[str, Any]:
    checks: list[dict[str, str]] = []
    missing: dict[str, dict[str, float]] = {}
    numeric_summary: dict[str, dict[str, dict[str, float]]] = {}

    # 1. schema -------------------------------------------------------------------------------------
    for name in S.ALL_TABLES:
        spec = S.TABLE_SPECS[name]
        if name not in tables:
            checks.append(_check(f"schema.{name}", name, "table present", "fail", "table missing"))
            continue
        df = tables[name]
        absent = [c for c in spec.required_columns if c not in df.columns]
        checks.append(_check(
            f"schema.{name}", name, "required columns",
            "fail" if absent else "pass",
            f"missing columns: {absent}" if absent else f"{df.shape[1]} columns, {len(df)} rows",
        ))

    # 2. primary key uniqueness ---------------------------------------------------------------------
    for name, spec in S.TABLE_SPECS.items():
        if spec.key and name in tables and spec.key in tables[name].columns:
            dup = int(tables[name][spec.key].duplicated().sum())
            checks.append(_check(f"pk.{name}", name, f"unique key {spec.key}", "fail" if dup else "pass",
                                 f"{dup} duplicated keys"))

    # 3. referential integrity ---------------------------------------------------------------------
    for name, spec in S.TABLE_SPECS.items():
        if name not in tables:
            continue
        for col, parent in spec.foreign_keys:
            if col not in tables[name].columns or parent not in tables or col not in tables[parent].columns:
                continue
            valid_ids = tables[parent][col]
            if parent == S.APPLICATION_TRAIN and S.ID in tables.get(S.APPLICATION_TEST, {}):
                valid_ids = pd.concat([valid_ids, tables[S.APPLICATION_TEST][S.ID]], ignore_index=True)
                parent = "application_train or application_test"
            orphan = int((~tables[name][col].isin(valid_ids)).sum())
            checks.append(_check(f"fk.{name}.{col}", name, f"{col} -> {parent}", "warn" if orphan else "pass",
                                 f"{orphan} orphan rows"))

    # 4. target ------------------------------------------------------------------------------------
    app = tables.get(S.APPLICATION_TRAIN)
    target_stats: dict[str, float] = {}
    if app is not None and S.TARGET in app.columns:
        y = app[S.TARGET]
        bad = int(y.sum())
        n = int(len(y))
        bad_rate = bad / n if n else float("nan")
        target_stats = {"rows": n, "bad": bad, "bad_rate": round(bad_rate, 6), "good": n - bad}
        issues = []
        if y.isna().any():
            issues.append(f"{int(y.isna().sum())} missing")
        if not set(y.dropna().unique()) <= {0, 1}:
            issues.append(f"unexpected values {sorted(set(y.dropna().unique()))[:5]}")
        checks.append(_check("target.values", S.APPLICATION_TRAIN, "binary target 0/1 without NA",
                             "fail" if issues else "pass", "; ".join(issues) or f"bad rate = {bad_rate:.4%}"))
        ratio = (n - bad) / bad if bad else float("inf")
        checks.append(_check("target.imbalance", S.APPLICATION_TRAIN, "class imbalance", "warn" if ratio > 5 else "pass",
                             f"good:bad = {ratio:.1f}:1"))
        special_rate = bad_rate
        if special_rate < 0.01 or special_rate > 0.5:
            checks.append(_check("target.range", S.APPLICATION_TRAIN, "bad rate plausibility", "warn",
                                 f"bad rate {bad_rate:.2%} outside typical retail range"))

    # 5. train/test id overlap ---------------------------------------------------------------------
    if S.ID in tables.get(S.APPLICATION_TEST, {}) and app is not None and S.ID in app:
        overlap = len(set(app[S.ID]) & set(tables[S.APPLICATION_TEST][S.ID]))
        checks.append(_check("split.id_overlap", S.APPLICATION_TEST, "no SK_ID_CURR shared with train",
                             "fail" if overlap else "pass", f"{overlap} shared ids"))

    # 6-9. per-table missingness, duplicates, constants, sentinels -----------------------------------
    sentinel_cols = S.SPECIAL_DAYS_COLUMNS
    for name in S.ALL_TABLES:
        if name not in tables:
            continue
        df = tables[name]
        miss = df.isna().mean().sort_values(ascending=False)
        missing[name] = {c: round(float(v), 4) for c, v in miss.items() if v > 1e-9}
        dup_rows = int(df.duplicated().sum())
        if dup_rows:
            checks.append(_check(f"dup_rows.{name}", name, "duplicate full rows", "warn", f"{dup_rows} rows"))
        nunique = df.nunique(dropna=False)
        const = [c for c in df.columns if nunique[c] <= 1]
        if const:
            checks.append(_check(f"constant.{name}", name, "constant columns", "warn", f"{const}"))
        high_missing = [c for c in df.columns if df[c].isna().mean() >= 0.8]
        if high_missing:
            checks.append(_check(f"missing.{name}", name, "columns >= 80% missing", "warn", f"{len(high_missing)}: {high_missing[:12]}"))
        for col in sentinel_cols.get(name, ()):
            if col in df.columns:
                cnt = int((df[col] == S.SPECIAL_DAYS).sum())
                checks.append(_check(f"sentinel.{name}.{col}", name, f"{col} == {S.SPECIAL_DAYS}", "warn" if cnt else "pass",
                                     f"{cnt} rows ({cnt / max(len(df), 1):.2%}); convert to NaN + flag"))
        if name.startswith("application"):
            if "DAYS_BIRTH" in df.columns:
                neg = int((df["DAYS_BIRTH"] > 0).sum())
                checks.append(_check(f"days_birth.{name}", name, "DAYS_BIRTH <= 0", "warn" if neg else "pass", f"{neg} positive"))
            if "AMT_INCOME_TOTAL" in df.columns:
                bad_inc = int((df["AMT_INCOME_TOTAL"] <= 0).sum())
                checks.append(_check(f"income.{name}", name, "AMT_INCOME_TOTAL > 0", "warn" if bad_inc else "pass", f"{bad_inc} non-positive"))
            if "CODE_GENDER" in df.columns:
                xna = int((df["CODE_GENDER"] == S.SENTINEL_GENDER).sum())
                checks.append(_check(f"gender.{name}", name, "CODE_GENDER == XNA", "warn" if xna else "pass", f"{xna} rows"))
        spec = S.TABLE_SPECS[name]
        if spec.months_column and S.MONTHS_BALANCE in df.columns:
            post = int((df[S.MONTHS_BALANCE] > 0).sum())
            checks.append(_check(f"pit.{name}", name, "MONTHS_BALANCE > 0 (post-application) rows",
                                 "warn" if post else "pass",
                                 f"{post} rows ({post / max(len(df), 1):.2%}) -> dropped when CRIP_PIT_STRICT=true"))
        pit_day_cols = {
            S.BUREAU: ("DAYS_CREDIT", "DAYS_CREDIT_UPDATE"),
            S.PREVIOUS_APPLICATION: ("DAYS_DECISION",),
            S.INSTALLMENTS_PAYMENTS: ("DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"),
        }.get(name, ())
        for col in pit_day_cols:
            if col in df.columns:
                post = int((df[col] > 0).sum())
                action = "masked to NaN" if col == "DAYS_ENTRY_PAYMENT" else "dropped"
                checks.append(_check(f"pit.{name}.{col}", name, f"{col} > 0 (post-application) rows",
                                     "warn" if post else "pass",
                                     f"{post} rows ({post / max(len(df), 1):.2%}) -> {action} when CRIP_PIT_STRICT=true"))
        # numeric summary for application table (EDA baseline)
        if name in (S.APPLICATION_TRAIN,):
            num = df.select_dtypes(include=[np.number]).drop(columns=[c for c in (S.ID, S.TARGET) if c in df.columns])
            rows = {}
            for col in num.columns:
                s = num[col].dropna()
                if len(s) == 0:
                    continue
                q1, q3 = s.quantile([0.25, 0.75])
                iqr = q3 - q1
                outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
                rows[col] = {"mean": float(s.mean()), "std": float(s.std() or 0), "min": float(s.min()),
                             "p50": float(s.median()), "max": float(s.max()), "iqr_outliers": outliers,
                             "missing": float(df[col].isna().mean())}
            numeric_summary[name] = rows

    fails = sum(c["status"] == "fail" for c in checks)
    warns = sum(c["status"] == "warn" for c in checks)
    return {
        "source": source,
        "synthetic": source == "synthetic",
        "rows": {k: int(len(v)) for k, v in tables.items()},
        "target": target_stats,
        "checks": checks,
        "missing": missing,
        "numeric_summary": numeric_summary,
        "summary": {"pass": sum(c["status"] == "pass" for c in checks), "warn": warns, "fail": fails},
    }


def audit_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Data Quality Audit",
        "",
        f"- Source: **{report['source']}** (synthetic={report['synthetic']})",
        f"- Target: {report.get('target')}",
        f"- Checks: {report['summary']}",
        "",
        "| id | table | check | status | detail |",
        "|---|---|---|---|---|",
    ]
    for c in report["checks"]:
        lines.append(f"| {c['id']} | {c['table']} | {c['check']} | {c['status']} | {c['detail']} |")
    lines += ["", "## Top missing columns", ""]
    for table, cols in report["missing"].items():
        top = sorted(cols.items(), key=lambda kv: -kv[1])[:8]
        lines.append(f"- **{table}**: " + ", ".join(f"{k} {v:.1%}" for k, v in top))
    return "\n".join(lines) + "\n"
