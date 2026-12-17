"""Stratified train / validation / test split and CV folds (seeded, auditable)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from crip.config import Settings


@dataclass
class Split:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]  # CV folds inside train_idx only
    seed: int

    def summary(self, y: np.ndarray) -> dict:
        def part(idx):
            return {"n": int(len(idx)), "bad_rate": round(float(np.mean(y[idx])), 5)}

        return {"train": part(self.train_idx), "val": part(self.val_idx), "test": part(self.test_idx),
                "seed": self.seed, "cv_folds": len(self.folds)}


def make_split(y: np.ndarray, settings: Settings) -> Split:
    """Test set is carved out first and never used for fitting anything."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=settings.test_size, random_state=settings.seed, stratify=y)
    train, val = train_test_split(dev, test_size=settings.val_size, random_state=settings.seed, stratify=y[dev])
    train, val, test = np.sort(train), np.sort(val), np.sort(test)
    skf = StratifiedKFold(n_splits=settings.n_splits, shuffle=True, random_state=settings.seed)
    folds = [(tr, va) for tr, va in skf.split(train, y[train])]
    return Split(train_idx=train, val_idx=val, test_idx=test, folds=folds, seed=settings.seed)


def select(df: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    return df.iloc[idx].reset_index(drop=True)
