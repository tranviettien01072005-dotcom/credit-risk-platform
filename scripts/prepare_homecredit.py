"""Reproduce the local Home Credit sample without modifying existing model data."""
import argparse
import tempfile
from pathlib import Path

from crip.config import Settings
from crip.data.io import _load_real, get_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare the existing sample with a fresh extraction")
    parser.add_argument("--output", type=Path, default=Path("data/processed/homecredit_demo"))
    args = parser.parse_args()
    target = args.output
    if target.exists() and not args.verify:
        parser.error(f"{target} already exists. Use --verify or choose a new --output.")
    target.parent.mkdir(parents=True, exist_ok=True)
    settings = Settings(raw_dir=Path("data/raw"), data_source="real", seed=42, max_rows=8000)
    tables, _ = _load_real(settings, test_limit=500)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        sample = Path(work) / "sample"
        sample.mkdir()
        for name, table in tables.items():
            table.to_csv(sample / f"{name}.csv", index=False)
            print(name, len(table), flush=True)
        local = settings.model_copy(update={"max_rows": None, "raw_dir": sample})
        _, info = get_dataset(local)
        if args.verify:
            _, current = get_dataset(local.model_copy(update={"raw_dir": target}))
            if current.fingerprint != info.fingerprint:
                raise SystemExit(f"Sample mismatch: {current.fingerprint} != {info.fingerprint}")
        else:
            sample.rename(target)
        print("Home Credit sample", target, info.fingerprint)


if __name__ == "__main__":
    main()
