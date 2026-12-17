"""Dataset ingestion for real Home Credit CSVs and the synthetic fallback, with parquet caching."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from crip.config import Settings
from crip.data import schema as S
from crip.data.synthetic import generate_dataset


@dataclass
class DatasetInfo:
    source: str  # "real" | "synthetic"
    synthetic: bool
    tables: dict[str, dict] = field(default_factory=dict)  # table -> {rows, cols}
    fingerprint: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cache_dir(settings: Settings) -> Path:
    return settings.processed_dir / f"dataset_{settings.synthetic_rows}_{settings.synthetic_test_rows}_{settings.seed}"


def _fingerprint(tables: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for name in sorted(tables):
        df = tables[name]
        h.update(f"{name}:{df.shape}:{','.join(map(str, df.columns))}".encode())
        for start in range(0, len(df), 100_000):
            rows = pd.util.hash_pandas_object(df.iloc[start:start + 100_000], index=False)
            h.update(rows.to_numpy().tobytes())
    return h.hexdigest()[:16]


def _info(tables: dict[str, pd.DataFrame], source: str) -> DatasetInfo:
    info = DatasetInfo(
        source=source,
        synthetic=(source == "synthetic"),
        tables={k: {"rows": int(len(v)), "cols": int(v.shape[1])} for k, v in tables.items()},
        fingerprint=_fingerprint(tables),
    )
    if info.synthetic:
        info.notes.append(
            "SYNTHETIC data: schema-faithful simulation with a latent risk factor; numbers validate the "
            "pipeline only and are NOT Home Credit results."
        )
    return info


def save_dataset(tables: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(directory / f"{name}.parquet", index=False)


def load_parquet_dataset(directory: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(directory / f"{name}.parquet") for name in S.ALL_TABLES}


def _load_real(settings: Settings, *, test_limit: int | None = None):
    """Filter histories while streaming. The bureau table must precede bureau_balance."""
    tables = {}
    notes = []
    paths = {name: settings.csv_path(name) for name in S.ALL_TABLES}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Supply all eight Home Credit tables as CSV or CSV.gz.")

    for name, limit in [(S.APPLICATION_TRAIN, settings.max_rows), (S.APPLICATION_TEST, test_limit)]:
        frame = pd.read_csv(paths[name], low_memory=False)
        if limit and limit < len(frame):
            frame = frame.sample(limit, random_state=settings.seed).reset_index(drop=True)
            notes.append(f"{name} subsampled to {limit} rows using seed {settings.seed}")
        tables[name] = frame

    customers = pd.concat([tables[S.APPLICATION_TRAIN][S.ID], tables[S.APPLICATION_TEST][S.ID]])
    for name, path in paths.items():
        if name in tables:
            continue
        if not notes:
            tables[name] = pd.read_csv(path, low_memory=False)
            continue
        key = S.BUREAU_ID if name == S.BUREAU_BALANCE else S.ID
        keep = tables[S.BUREAU][key] if key == S.BUREAU_ID else customers
        with pd.read_csv(path, chunksize=150_000, low_memory=False) as chunks:
            tables[name] = pd.concat((part.loc[part[key].isin(keep)] for part in chunks), ignore_index=True)
    return tables, notes


def get_dataset(settings: Settings) -> tuple[dict[str, pd.DataFrame], DatasetInfo]:
    """Load real data when available, otherwise the cached/generated synthetic dataset."""
    if settings.is_real:
        tables, notes = _load_real(settings)
        info = _info(tables, "real")
        info.notes.extend(notes)
        return tables, info
    cache = _cache_dir(settings)
    marker = cache / "COMPLETE"
    if marker.is_file():
        try:
            tables = load_parquet_dataset(cache)
            info = _info(tables, "synthetic")
            if marker.read_text(encoding="utf-8") == "v2:" + info.fingerprint:
                return tables, info
        except (OSError, ValueError):
            pass  # Partial or corrupt parquet cache. Rebuild from the deterministic seed.
    return _generate_cached(settings)


def save_info(info: DatasetInfo, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info.to_dict(), indent=2), encoding="utf-8")


def _generate_cached(settings: Settings) -> tuple[dict[str, pd.DataFrame], DatasetInfo]:
    tables = generate_dataset(settings.synthetic_rows, settings.synthetic_test_rows, settings.seed)
    cache = _cache_dir(settings)
    marker = cache / "COMPLETE"
    marker.unlink(missing_ok=True)
    save_dataset(tables, cache)
    info = _info(tables, "synthetic")
    marker.write_text("v2:" + info.fingerprint, encoding="utf-8")
    return tables, info


def make_synthetic(settings: Settings) -> DatasetInfo:
    return _generate_cached(settings)[1]
