"""Local model registry (JSON index + joblib artifacts) with optional MLflow mirroring and audit trail."""
from __future__ import annotations

import hashlib
import json
import math
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


@dataclass
class RegistryEntry:
    name: str
    version: str
    path: str
    created_at: str
    data_fingerprint: str
    synthetic: bool
    seed: int
    metrics: dict = field(default_factory=dict)
    hyperparams: dict = field(default_factory=dict)
    data_source: str = "unknown"
    role: str = "challenger"  # challenger | champion | retired
    notes: str = ""
    artifact_sha256: str = ""


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.models_dir = self.root / "models"
        self.index_path = self.root / "index.json"
        self.audit_path = self.root / "audit_log.jsonl"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self.index_path.write_text("[]", encoding="utf-8")

    # ------------------------------------------------------------------ audit
    def audit(self, action: str, actor: str = "crip", **details) -> None:
        rec = {"timestamp": _now(), "actor": actor, "action": action, "details": _jsonable(details)}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    def audit_log(self) -> list[dict]:
        if not self.audit_path.exists():
            return []
        return [json.loads(line) for line in self.audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # ------------------------------------------------------------------ index
    def _save(self, entries):
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(_jsonable(entries), indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def entries(self) -> list[dict]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def table(self) -> pd.DataFrame:
        rows = self.entries()
        if not rows:
            return pd.DataFrame(columns=["name", "version", "role", "created_at", "data_source", "synthetic", "roc_auc", "gini", "ks"])
        out = pd.DataFrame(rows)
        for m in ("roc_auc", "gini", "ks", "brier"):
            out[m] = [e.get("metrics", {}).get(m) for e in rows]
        keep = [c for c in ["name", "version", "role", "created_at", "data_source", "synthetic", "roc_auc", "gini", "ks", "brier"] if c in out.columns]
        return out[keep]

    def register(self, name: str, model, *, metrics: dict, hyperparams: dict, data_fingerprint: str,
                 synthetic: bool, data_source: str, seed: int, version: str | None = None,
                 role: str = "challenger", notes: str = "") -> RegistryEntry:
        entries = self.entries()
        existing = [e for e in entries if e["name"] == name]
        version = version or f"v{len(existing) + 1}"
        model_dir = self.models_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / f"{version}.joblib"
        joblib.dump(model, model_path)
        entry = RegistryEntry(name=name, version=version, path=model_path.relative_to(self.root).as_posix(), created_at=_now(),
                              data_fingerprint=data_fingerprint, synthetic=synthetic, seed=seed,
                              metrics=_jsonable(metrics), hyperparams=_jsonable(hyperparams), data_source=data_source,
                              role=role, notes=notes, artifact_sha256=_file_sha256(model_path))
        entries = [e for e in entries if not (e["name"] == name and e["version"] == version)]
        entries.append(entry.__dict__)
        self._save(entries)
        self.audit("register_model", name=name, version=version, role=role, data_fingerprint=data_fingerprint,
                   synthetic=synthetic, roc_auc=metrics.get("roc_auc"))
        return entry

    def champion(self) -> dict:
        champs = [e for e in self.entries() if e.get("role") == "champion"]
        if not champs:
            raise KeyError("no champion registered; run `python -m crip train` first")
        return champs[-1]

    def load(self, name: str, version: str | None = None) -> tuple[Any, dict]:
        candidates = [e for e in self.entries() if e["name"] == name]
        if not candidates:
            raise KeyError(f"model {name!r} not in registry")
        if version is None:
            champions = [e for e in candidates if e.get("role") == "champion"]
            entry = champions[-1] if champions else candidates[-1]
        else:
            entry = next(e for e in candidates if e["version"] == version)
        artifact_path = self.root / Path(entry["path"].replace("\\", "/"))
        expected_hash = entry.get("artifact_sha256")
        if expected_hash:
            actual_hash = _file_sha256(artifact_path)
            if actual_hash != expected_hash:
                raise ValueError(f"Artifact checksum mismatch for {name}:{entry['version']}")
        model = joblib.load(artifact_path)
        self.audit("load_model", name=name, version=entry["version"])
        return model, entry

    def set_champion(self, name: str, version: str) -> None:
        """Explicitly mark one registered version as the only champion (retires previous champions)."""
        entries = self.entries()
        if not any(e["name"] == name and e["version"] == version for e in entries):
            raise KeyError(f"{name}:{version} not registered")
        for e in entries:
            if e.get("role") == "champion":
                e["role"] = "retired"
            if e["name"] == name and e["version"] == version:
                e["role"] = "champion"
        self._save(entries)
        self.audit("set_champion", name=name, version=version)

    def promote(self, name: str, version: str, challenger_metrics: dict | None = None, min_auc_gain: float = 0.0) -> dict:
        """Champion-challenger promotion: only replaces the champion if AUC improves by min_auc_gain."""
        entries = self.entries()
        target = next((e for e in entries if e["name"] == name and e["version"] == version), None)
        if target is None:
            raise KeyError(f"{name}:{version} not registered")
        current = [e for e in entries if e.get("role") == "champion"]
        cur_auc = float(current[-1]["metrics"]["val_roc_auc"]) if current else -1.0
        new_auc = float(target["metrics"]["val_roc_auc"])
        promoted = (not current) or (new_auc >= cur_auc + min_auc_gain)
        if promoted:
            for e in entries:
                if e.get("role") == "champion":
                    e["role"] = "retired"
            target["role"] = "champion"
            self._save(entries)
            self.audit("promote_champion", name=name, version=version, previous_auc=cur_auc, new_auc=new_auc)
        else:
            self.audit("promotion_rejected", name=name, version=version, champion_auc=cur_auc, challenger_auc=new_auc)
        return {"promoted": bool(promoted), "champion_auc": cur_auc, "challenger_auc": new_auc,
                "decision": "promoted" if promoted else "kept_champion"}

    def environment(self) -> dict:
        import sklearn, scipy, pandas  # local import keeps module import cheap

        return {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                "pandas": pandas.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}

    def log_to_mlflow(self, entry: dict, tracking_uri: str | None = None) -> bool:
        """Optional mirror to MLflow if installed; returns False when MLflow is unavailable."""
        try:
            import mlflow
        except ImportError:
            return False
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name=f"{entry['name']}_{entry['version']}"):
            mlflow.log_params({k: v for k, v in {**entry.get("hyperparams", {}), "seed": entry.get("seed")}.items()
                               if isinstance(v, (int, float, str, bool))})
            mlflow.log_metrics({k: float(v) for k, v in entry.get("metrics", {}).items() if isinstance(v, (int, float))})
            mlflow.set_tags({"data_fingerprint": entry.get("data_fingerprint"), "synthetic": str(entry.get("synthetic")),
                             "data_source": entry.get("data_source")})
            mlflow.log_artifact(str(self.root / entry["path"]))
        return True
