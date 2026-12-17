"""FastAPI service: scoring, ECL simulation, policy check, governance and monitoring summaries."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from crip.config import Settings
from crip.governance.registry import ModelRegistry
from crip.risk import engine
from crip.service.scoring import ScoringService, ecl_assessment

EXAMPLES_APP = {
    "NAME_CONTRACT_TYPE": "Cash loans", "CODE_GENDER": "F", "FLAG_OWN_CAR": "N", "FLAG_OWN_REALTY": "Y",
    "CNT_CHILDREN": 1, "AMT_INCOME_TOTAL": 135000, "AMT_CREDIT": 405000, "AMT_ANNUITY": 20250,
    "AMT_GOODS_PRICE": 364500, "NAME_INCOME_TYPE": "Working", "NAME_EDUCATION_TYPE": "Secondary / secondary special",
    "NAME_FAMILY_STATUS": "Married", "NAME_HOUSING_TYPE": "House / apartment", "DAYS_BIRTH": -13500,
    "DAYS_EMPLOYED": -1800, "DAYS_REGISTRATION": -4000, "DAYS_ID_PUBLISH": -1200, "OCCUPATION_TYPE": "Laborers",
    "CNT_FAM_MEMBERS": 3, "REGION_RATING_CLIENT": 2, "REGION_RATING_CLIENT_W_CITY": 2,
    "EXT_SOURCE_1": 0.31, "EXT_SOURCE_2": 0.45, "EXT_SOURCE_3": 0.28, "FLAG_DOCUMENT_3": 1,
    "AMT_REQ_CREDIT_BUREAU_YEAR": 2,
}


class ECLRequest(BaseModel):
    pd: float = Field(ge=0, le=1)
    drawn: float = Field(ge=0)
    undrawn: float = Field(0.0, ge=0)
    contract_type: str = "Cash loans"
    pd_origination: float | None = Field(None, ge=0, le=1)
    days_past_due: int = Field(0, ge=0)
    default_flag: bool = False


class ECLResponse(BaseModel):
    stage: int
    pd: float
    lgd: float
    ead: float
    ccf: float
    eir: float
    ecl_12m: float
    ecl_lifetime: float
    ecl_recognised: float
    assumption_based: bool
    note: str


class PolicyRequest(BaseModel):
    pd: float = Field(ge=0, le=1)
    score: float
    dti: float = 0.0
    lti: float = 0.0


class Application(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    SK_ID_CURR: int | None = Field(None, gt=0)
    AMT_CREDIT: float = Field(gt=0)
    AMT_INCOME_TOTAL: float | None = Field(None, gt=0)
    AMT_ANNUITY: float | None = Field(None, ge=0)
    DAYS_BIRTH: int | None = Field(None, lt=0)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    application: Application
    top_k_reasons: int = Field(3, ge=0, le=20)


class BatchRequest(BaseModel):
    applications: list[Application] = Field(min_length=1, max_length=500)
    top_k_reasons: int = Field(3, ge=0, le=20)


class ScoreResponse(BaseModel):
    history_available: bool
    synthetic: bool
    data_source: str
    model: str
    pd: float
    score: float
    grade: str
    decision: str
    threshold: float
    reasons: list[dict[str, Any]] = []


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(
        title="Credit Risk Intelligence Platform API",
        version="0.1.0",
        description="PD scoring, scorecard, simulated ECL, policy rules. Synthetic-data results are labelled.",
    )

    app.state.settings = settings
    registry = ModelRegistry(settings.artifacts_dir / "registry")

    @lru_cache(maxsize=1)
    def cached_service(revision: int) -> ScoringService:
        return ScoringService(settings, registry)

    def service() -> ScoringService:
        return cached_service(registry.index_path.stat().st_mtime_ns)

    def _svc() -> ScoringService:
        try:
            return service()
        except KeyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict:
        try:
            entry = service().entry
            return {"status": "ok", "champion": f"{entry['name']}:{entry['version']}", "synthetic": entry["synthetic"]}
        except KeyError:
            return {"status": "degraded", "detail": "no champion model registered; run `python -m crip train`"}

    @app.get("/model/info")
    def model_info() -> dict:
        return _svc().model_info()

    def assess(rows: list[Application], k: int):
        svc = _svc()
        frame = pd.DataFrame([row.model_dump(exclude_none=True) for row in rows])
        try:
            return svc.score_applications(frame, k).to_dict("records")
        except FileNotFoundError as exc:
            raise HTTPException(503, "History dataset unavailable") from exc
        except ValueError as exc:
            if "fingerprint" in str(exc).lower():
                raise HTTPException(409, str(exc)) from exc
            raise HTTPException(422, "Check application fields and model dataset") from exc
        except TypeError as exc:
            raise HTTPException(422, "Check application fields and model dataset") from exc

    @app.post("/score", response_model=ScoreResponse)
    def score(payload: ScoreRequest | Application):
        if isinstance(payload, ScoreRequest):
            return assess([payload.application], payload.top_k_reasons)[0]
        return assess([payload], 3)[0]

    @app.post("/score/batch", response_model=list[ScoreResponse])
    def score_batch(payload: BatchRequest):
        return assess(payload.applications, payload.top_k_reasons)

    @app.post("/ecl", response_model=ECLResponse)
    def ecl(req: ECLRequest) -> dict:
        return ecl_assessment(**req.model_dump())

    @app.post("/policy")
    def policy(req: PolicyRequest) -> dict:
        res = engine.credit_policy([req.pd], [req.score], [req.dti], [req.lti]).iloc[0].to_dict()
        return {"decision": res["decision"], "reason": res["reason"], "rules": engine.DEFAULT_POLICY}

    @app.get("/governance/models")
    def models() -> list[dict]:
        tbl = registry.table()
        return tbl.astype(object).where(tbl.notna(), None).to_dict(orient="records")

    def check_report(version: str, fingerprint: str | None = None):
        entry = _svc().entry
        if version != f"{entry['name']}:{entry['version']}" or (
            fingerprint is not None and fingerprint != entry["data_fingerprint"]
        ):
            raise HTTPException(409, "Report does not match the current model. Run monitor and analyze again.")

    @app.get("/benchmark/summary")
    def benchmark_summary() -> dict:
        path = Path(settings.reports_dir) / "benchmark.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="run `python -m crip train` first")
        raw = json.loads(path.read_text(encoding="utf-8"))
        entry = _svc().entry
        fp = raw.get("data", {}).get("fingerprint")
        if fp is not None and fp != entry["data_fingerprint"]:
            raise HTTPException(409, "Benchmark report does not match the current model dataset.")
        return {"champion": raw["champion"], "data": raw["data"], "split": raw["split"], "results": raw["results"]}

    @app.get("/monitoring/summary")
    def monitoring_summary() -> dict:
        path = Path(settings.reports_dir) / "monitoring.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="run `python -m crip monitor` first")
        report = json.loads(path.read_text(encoding="utf-8"))
        check_report(report["model"])
        return report

    @app.get("/dashboard/summary")
    def dashboard_summary() -> dict:
        path = Path(settings.reports_dir) / "dashboard_data.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="run `python -m crip analyze` first")
        report = json.loads(path.read_text(encoding="utf-8"))
        meta = report["meta"]
        check_report(meta["champion"], meta["fingerprint"])
        monitoring = Path(settings.reports_dir) / "monitoring.json"
        if monitoring.exists():
            latest = json.loads(monitoring.read_text(encoding="utf-8"))
            report["monitoring"] = latest if latest["model"] == meta["champion"] else None
        return report

    dist = Path("dashboard/dist")
    if not dist.exists():
        candidate = Path(__file__).resolve().parents[3] / "dashboard" / "dist"
        if candidate.exists():
            dist = candidate
    if dist.exists():
        app.mount("/app", StaticFiles(directory=str(dist), html=True), name="dashboard")

    @app.get("/", include_in_schema=False)
    def root():
        if dist.exists():
            return RedirectResponse("/app/")
        return RedirectResponse("/docs")

    return app


def __getattr__(name: str):
    if name == "app":
        return create_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
