"""Model card and data card generation (markdown) for governance documentation."""
from __future__ import annotations

from datetime import datetime, timezone


def model_card(entry: dict, *, intended_use: str, limitations: list[str], fairness: dict | None = None,
               calibration: dict | None = None) -> str:
    m = entry.get("metrics", {})
    lines = [
        f"# Model Card — {entry['name']} {entry['version']}",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Role in registry: **{entry.get('role')}**",
        f"- Data source: **{entry.get('data_source')}** (synthetic={entry.get('synthetic')}), fingerprint `{entry.get('data_fingerprint')}`",
        f"- Seed: {entry.get('seed')}",
        "",
        "## Intended use",
        intended_use,
        "",
        "## Model details",
        f"- Type: {entry['name']}",
        f"- Hyperparameters: `{entry.get('hyperparams')}`",
        "",
        "## Performance (hold-out test set, never used for fitting or tuning)",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in m.items():
        if not k.startswith("val_") and isinstance(v, (int, float)):
            lines.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    if calibration:
        lines += ["", "## Calibration", "", "| metric | value |", "|---|---|"]
        for k, v in calibration.items():
            if not k.startswith("val_") and isinstance(v, (int, float)):
                lines.append(f"| {k} | {v:.4f} |")
    if fairness:
        lines += ["", "## Fairness diagnostics", "", f"- Reference group: {fairness.get('reference_group')}",
                  f"- Minimum approval-rate ratio: {fairness.get('min_approval_rate_ratio')}",
                  f"- Groups flagged (< 0.80): {fairness.get('flagged_groups')}"]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in limitations]
    lines += ["", "> This card is auto-generated from registry metadata. It is not a regulatory validation report."]
    return "\n".join(lines) + "\n"


def data_card(info: dict, audit: dict) -> str:
    lines = [
        "# Data Card — Home Credit Default Risk",
        "",
        f"- Source: **{info.get('source')}** (synthetic={info.get('synthetic')})",
        f"- Fingerprint: `{info.get('fingerprint')}`",
        f"- Target: {audit.get('target')}",
        f"- Audit summary: {audit.get('summary')}",
        "",
        "## Tables",
        "",
        "| table | rows | columns |",
        "|---|---|---|",
    ]
    for name, meta in info.get("tables", {}).items():
        lines.append(f"| {name} | {meta.get('rows')} | {meta.get('cols')} |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in info.get("notes", [])]
    lines += [
        "- Target: `TARGET=1` marks payment difficulty. A 12-month horizon is a simulation assumption.",
        "- No application date exists in real Home Credit data -> out-of-time validation is not possible on real data.",
        "- Child tables can contain months after the application date; `CRIP_PIT_STRICT=true` keeps MONTHS_BALANCE <= 0 only.",
        "- No recovery, exposure-at-default, EAD at default or SICR history -> LGD/EAD/CCF/staging are assumptions.",
        "- Protected attributes: only gender and age are available; fairness analysis is limited to them (proxies exist).",
        "",
        "> Synthetic dataset = schema-faithful simulation with a latent risk factor. Its metrics validate the pipeline, not credit risk performance.",
    ]
    return "\n".join(lines) + "\n"
