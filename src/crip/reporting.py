"""Tiny markdown table writer so reports do not depend on the optional `tabulate` package."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _fmt(v, floatfmt: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return format(float(v), floatfmt)
    return str(v).replace("|", "\\|").replace("\n", " ")


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f", max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, floatfmt) for v in row) + " |")
    return "\n".join(lines)
