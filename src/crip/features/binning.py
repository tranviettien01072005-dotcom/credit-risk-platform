"""Binning algorithms: equal-width, equal-frequency, decision-tree, optimal (dynamic programming) + monotonic.

All binners learn ONLY from the training fold passed to `fit(x, y)` and never see other rows.
Interface: fit(x: Series, y: array | None) -> self, transform(x: Series) -> Series[str] of bin labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MISSING = "MISSING"
RARE = "RARE"
INF = np.inf


def _labels(n: int) -> list[str]:
    return [f"b{i}" for i in range(n)]


def _apply_edges(x: pd.Series, edges: np.ndarray) -> pd.Series:
    vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    idx = np.searchsorted(edges, vals, side="left")
    out = pd.Series([f"b{i}" for i in idx], index=x.index, dtype=object)
    out[pd.isna(x)] = MISSING
    return out


def _fmt_edge(v: float) -> str:
    if abs(v) >= 1000 or (abs(v) > 0 and abs(v) < 1e-3):
        return f"{v:,.4g}"
    return f"{v:.4g}"


class _NumericBinner:
    edges_: np.ndarray
    method_: str = "numeric"

    def _set_edges(self, edges: np.ndarray) -> None:
        self.edges_ = np.unique(np.asarray(edges, dtype=float))
        self.edges_ = self.edges_[np.isfinite(self.edges_)]

    def bin_intervals(self) -> dict[str, str]:
        edges = getattr(self, "edges_", np.array([], dtype=float))
        if len(edges) == 0:
            return {"b0": "(-inf, +inf)", MISSING: MISSING}
        out = {"b0": f"<= {_fmt_edge(float(edges[0]))}"}
        for i in range(1, len(edges)):
            out[f"b{i}"] = f"({_fmt_edge(float(edges[i - 1]))}, {_fmt_edge(float(edges[i]))}]"
        out[f"b{len(edges)}"] = f"> {_fmt_edge(float(edges[-1]))}"
        out[MISSING] = MISSING
        return out

    def transform(self, x: pd.Series) -> pd.Series:
        return _apply_edges(x, self.edges_)

    def fit_transform(self, x: pd.Series, y=None) -> pd.Series:
        return self.fit(x, y).transform(x)


class EqualWidthBinner(_NumericBinner):
    method_ = "equal_width"

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins

    def fit(self, x: pd.Series, y=None):
        v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
        lo, hi = v.min(), v.max()
        self._set_edges(np.linspace(lo, hi, self.n_bins + 1)[1:-1])
        return self


class EqualFrequencyBinner(_NumericBinner):
    method_ = "equal_frequency"

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins

    def fit(self, x: pd.Series, y=None):
        v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
        q = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self._set_edges(np.quantile(v, q))
        return self


class DecisionTreeBinner(_NumericBinner):
    method_ = "decision_tree"

    def __init__(self, max_bins: int = 8, min_leaf_fraction: float = 0.05, seed: int = 42):
        self.max_bins = max_bins
        self.min_leaf_fraction = min_leaf_fraction
        self.seed = seed

    def fit(self, x: pd.Series, y):
        from sklearn.tree import DecisionTreeClassifier

        xv = pd.to_numeric(x, errors="coerce")
        mask = xv.notna().to_numpy()
        Xt = xv.to_numpy(float)[mask].reshape(-1, 1)
        yt = np.asarray(y)[mask]
        leaf = max(int(self.min_leaf_fraction * len(yt)), 20)
        tree = DecisionTreeClassifier(max_leaf_nodes=self.max_bins, min_samples_leaf=leaf,
                                      random_state=self.seed).fit(Xt, yt)
        thr = tree.tree_.threshold[tree.tree_.feature == 0]
        self._set_edges(thr)
        return self


@dataclass
class OptimalBinningResult:
    edges: np.ndarray
    bin_stats: pd.DataFrame
    iv: float
    monotonic: str | None
    monotonic_enforced: bool


class OptimalBinner(_NumericBinner):
    """Optimal 1-D binning: dynamic programming maximising IV with min-bin-share, then PAV-like merges
    for the monotonic constraint (event rate increasing/decreasing with the feature)."""

    method_ = "optimal"

    def __init__(self, max_bins: int = 8, min_bin_share: float = 0.05, monotonic: str | None = "auto",
                 smoothing: float = 0.5, n_prebins: int = 64):
        if monotonic not in (None, "auto", "increasing", "decreasing"):
            raise ValueError("monotonic must be None, 'auto', 'increasing' or 'decreasing'")
        self.max_bins = max_bins
        self.min_bin_share = min_bin_share
        self.monotonic = monotonic
        self.smoothing = smoothing
        self.n_prebins = n_prebins

    @staticmethod
    def _iv(bad: np.ndarray, good: np.ndarray, smoothing: float) -> float:
        b = np.where(bad <= 0, smoothing, bad)
        g = np.where(good <= 0, smoothing, good)
        woe = np.log((b / b.sum()) / (g / g.sum()))
        return float(np.sum((b / b.sum() - g / g.sum()) * woe))

    def fit(self, x: pd.Series, y):
        xv = pd.to_numeric(x, errors="coerce")
        mask = xv.notna().to_numpy()
        xs = xv.to_numpy(float)[mask]
        ys = np.asarray(y)[mask].astype(float)
        n = len(xs)
        if n == 0 or len(np.unique(xs)) < 2:
            self._fallback(xs, ys)
            return self
        order = np.argsort(xs, kind="mergesort")
        xs_s, ys_s = xs[order], ys[order]

        # Group identical values so candidate cuts never split tied values, and place midpoints
        # strictly between consecutive segments so DP segments match `_apply_edges(..., side="left")`.
        uniq_vals, first_idx, uniq_counts = np.unique(xs_s, return_index=True, return_counts=True)
        U = len(uniq_vals)
        if U < 2:
            self._fallback(xs, ys)
            return self
        uniq_bad = np.add.reduceat(ys_s, first_idx)
        if U <= self.n_prebins:
            seg_n = uniq_counts
            seg_bad = uniq_bad
            seg_min = uniq_vals
            seg_max = uniq_vals
        else:
            cum_u = np.cumsum(uniq_counts)
            targets = np.linspace(0, n, self.n_prebins + 1)[1:-1]
            u_cuts = np.unique(np.clip(np.searchsorted(cum_u, targets, side="right"), 1, U - 1))
            seg_starts_u = np.concatenate([[0], u_cuts])
            seg_ends_u = np.concatenate([u_cuts, [U]])
            seg_n = np.add.reduceat(uniq_counts, seg_starts_u)
            seg_bad = np.add.reduceat(uniq_bad, seg_starts_u)
            seg_min = uniq_vals[seg_starts_u]
            seg_max = uniq_vals[seg_ends_u - 1]
        cut_values = 0.5 * (seg_max[:-1] + seg_min[1:])
        cum_n = np.concatenate([[0], np.cumsum(seg_n)]).astype(float)
        cum_bad = np.concatenate([[0], np.cumsum(seg_bad)]).astype(float)
        S = len(seg_n)
        min_n = self.min_bin_share * n
        s = self.smoothing

        # IV of every candidate bin (i, j] in one vectorised table: shape (S+1, S+1)
        ii = np.arange(S + 1)[:, None]
        jj = np.arange(S + 1)[None, :]
        nn = cum_n[None, :] - cum_n[:, None]
        bb = cum_bad[None, :] - cum_bad[:, None]
        gg = nn - bb
        valid = (nn >= min_n) & (jj > ii)
        Btot = np.where(cum_bad[-1] <= 0, s, cum_bad[-1])
        Gtot = np.where(cum_n[-1] - cum_bad[-1] <= 0, s, cum_n[-1] - cum_bad[-1])
        bs = np.where(bb <= 0, s, bb)
        gs = np.where(gg <= 0, s, gg)
        with np.errstate(divide="ignore", invalid="ignore"):
            iv_mat = np.where(valid, (bs / Btot - gs / Gtot) * np.log((bs / Btot) / (gs / Gtot)), -np.inf)

        NEG = -np.inf
        K = int(min(self.max_bins, S))
        dp = np.full((K + 1, S + 1), NEG)
        prev = np.full((K + 1, S + 1), -1, dtype=int)
        dp[0, 0] = 0.0
        for k in range(1, K + 1):
            row_prev, row, prow = dp[k - 1], dp[k], prev[k]
            for j in range(1, S + 1):
                # only boundaries i >= k-1 can hold k-1 non-empty bins before j
                cand = row_prev[:j] + iv_mat[:j, j]
                if np.all(np.isneginf(cand)):
                    continue
                i = int(np.argmax(cand))
                row[j], prow[j] = cand[i], i
        # choose K* with best total IV (more bins never hurts before min-bin / smoothing effects)
        if not np.isfinite(dp[1:, S]).any():
            self._set_edges(np.array([]))
            self.direction_ = None
            self.result_ = self._stats(xs, ys, [0, S], cut_values, enforced=False)
            return self
        best_k = int(np.argmax(dp[1:, S]) + 1)
        bounds = [S]
        k, j = best_k, S
        while k > 0:
            i = prev[k, j]
            bounds.append(int(i))
            j, k = i, k - 1
        bounds = sorted(set(bounds))  # boundary indices in segment space: 0=b0 < ... < S

        # --- monotonic constraint via adjacent-violation merging on bin event rates ---
        def bin_rates(bds: list[int]) -> list[float]:
            rates = []
            for a, b in zip(bds[:-1], bds[1:]):
                nn = cum_n[b] - cum_n[a]
                bb = (cum_bad[b] - cum_bad[a] + self.smoothing) / (nn + 2 * self.smoothing)
                rates.append(bb)
            return rates

        direction = None
        if self.monotonic == "auto":
            rates = bin_rates(bounds)
            if len(rates) >= 3:
                from scipy.stats import spearmanr

                rho = float(spearmanr(np.arange(len(rates)), rates).statistic)
                if np.isfinite(rho) and rho != 0:
                    direction = "increasing" if rho > 0 else "decreasing"
            if direction is None and len(rates) >= 2 and rates[-1] != rates[0]:
                direction = "increasing" if rates[-1] > rates[0] else "decreasing"
        elif self.monotonic in ("increasing", "decreasing"):
            direction = self.monotonic

        enforced = False
        if direction is not None:
            while len(bounds) > 2:
                rates = bin_rates(bounds)
                bad_adj = [(i, rates[i + 1] < rates[i]) if direction == "increasing" else (i, rates[i + 1] > rates[i])
                           for i in range(len(rates) - 1)]
                viol = [i for i, v in bad_adj if v]
                if not viol:
                    break
                # merge the violating pair with the smallest combined size (cheapest information loss)
                def merged_size(i):
                    return (cum_n[bounds[i + 2]] - cum_n[bounds[i]])
                i = min(viol, key=merged_size)
                del bounds[i + 1]
                enforced = True
        # final boundary values: midpoint strictly between segment b-1 max and segment b min
        edges = np.array([cut_values[b - 1] for b in bounds[1:-1]], dtype=float)
        self._set_edges(edges)
        self.direction_ = direction
        self.result_ = self._stats(xs, ys, bounds, cut_values, enforced=enforced)
        return self

    def _fallback(self, xs, ys) -> None:
        self._set_edges(np.array([]))
        self.result_ = OptimalBinningResult(np.array([]), pd.DataFrame(), 0.0, None, False)
        self.direction_ = None

    def _stats(self, xs: np.ndarray, ys: np.ndarray, bounds: list[int], cut_values: np.ndarray,
               enforced: bool = False) -> OptimalBinningResult:
        # bounds are in segment space; recompute segments from the fitted edges for an exact table
        labels = _apply_edges(pd.Series(xs), self.edges_)
        # rebuild the same boundaries as edges for table
        tbl = pd.DataFrame({"bin": labels.to_numpy(), "y": ys}).groupby("bin", sort=False)["y"].agg(["size", "sum"])
        tbl = tbl.rename(columns={"size": "count", "sum": "bad"}).reset_index()
        tbl["good"] = tbl["count"] - tbl["bad"]
        s = self.smoothing
        b = np.where(tbl["bad"] <= 0, s, tbl["bad"])
        g = np.where(tbl["good"] <= 0, s, tbl["good"])
        tbl["bad_rate"] = tbl["bad"] / tbl["count"]
        tbl["woe"] = np.log((b / b.sum()) / (g / g.sum()))
        tbl["iv"] = (b / b.sum() - g / g.sum()) * tbl["woe"]
        return OptimalBinningResult(self.edges_.copy(), tbl, float(tbl["iv"].sum()), self.monotonic, bool(enforced))


class CategoricalBinner:
    method_ = "categorical"

    def __init__(self, min_share: float = 0.01):
        self.min_share = min_share

    def fit(self, x: pd.Series, y=None):
        s = x.astype("string").fillna(MISSING)
        share = s.value_counts(normalize=True)
        self.categories_ = sorted(c for c, v in share.items() if v >= self.min_share and c != MISSING)
        return self

    def bin_intervals(self) -> dict[str, str]:
        cats = list(getattr(self, "categories_", [])) + [RARE, MISSING]
        return {c: c for c in cats}

    def transform(self, x: pd.Series) -> pd.Series:
        s = x.astype("string").fillna(MISSING)
        cats = set(self.categories_) | {MISSING}
        return s.where(s.isin(cats), RARE).astype(object)

    def fit_transform(self, x: pd.Series, y=None) -> pd.Series:
        return self.fit(x, y).transform(x)


def fit_binner(method: str, x: pd.Series, y=None, *, n_bins: int = 10, seed: int = 42,
               min_bin_share: float = 0.05, smoothing: float = 0.5):
    """Factory used by experiments: 'equal_width' | 'equal_frequency' | 'decision_tree' | 'optimal' | None."""
    if method == "equal_width":
        return EqualWidthBinner(n_bins).fit(x, y)
    if method == "equal_frequency":
        return EqualFrequencyBinner(n_bins).fit(x, y)
    if method == "decision_tree":
        return DecisionTreeBinner(max_bins=n_bins, seed=seed).fit(x, y)
    if method == "optimal":
        return OptimalBinner(max_bins=n_bins, min_bin_share=min_bin_share, monotonic="auto", smoothing=smoothing).fit(x, y)
    raise ValueError(f"unknown binning method: {method}")
