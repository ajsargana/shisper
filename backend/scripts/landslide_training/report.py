"""JSON + Markdown report output for a training run. Never writes to any
live corridor AOI's `config_snapshot` -- this module's only job is to
surface `TrainingResult` for human review."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from scripts.landslide_training.fit_model import TrainingResult

NOT_AUTO_APPLIED_BANNER = (
    "NOT AUTO-APPLIED. These proposed weights are a recommendation only. "
    "Applying them to any live corridor AOI's config_snapshot "
    "(landslide_hazard_weights in config/corridors/*.yaml, followed by "
    "/admin/corridors/reload) is a separate, deliberate human decision -- "
    "this script never does it."
)


def _sample_size_caveat(result: TrainingResult) -> str:
    return (
        f"n={result.n_samples} ({result.n_positives} real COOLR positives, "
        f"{result.n_negatives} generated pseudo-absence negatives). "
        "Negatives are synthetic (random background points excluded near known "
        "positives), not confirmed 'nothing happened here' ground truth -- unlike "
        "backtest.py's recall-only metric, AUC/confusion-matrix ARE computable "
        "here because real negatives exist, but they inherit whatever bias the "
        "pseudo-absence sampling strategy has. Treat this as a genuine signal, "
        "not a substitute for a real confirmed-negative inventory."
    )


def write_report(output_dir: Path, run_id: str, result: TrainingResult, metadata: dict) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    json_path = output_dir / f"{run_id}.json"
    payload = {
        "run_id": run_id,
        "generated_at": generated_at,
        "banner": NOT_AUTO_APPLIED_BANNER,
        "metadata": metadata,
        "sample_size_caveat": _sample_size_caveat(result),
        "n_samples": result.n_samples,
        "n_positives": result.n_positives,
        "n_negatives": result.n_negatives,
        "availability_pct": result.availability_pct,
        "imputed_medians": result.imputed_medians,
        "fold_metrics": [asdict(f) for f in result.fold_metrics],
        "mean_auc": result.mean_auc,
        "std_auc": result.std_auc,
        "mean_recall": result.mean_recall,
        "current_weights": result.current_weights,
        "proposed_weights": result.proposed_weights,
        "excluded_factors": list(result.excluded_factors),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = output_dir / f"{run_id}.md"
    lines = [
        f"# Landslide hazard weight calibration -- run `{run_id}`",
        "",
        f"**{NOT_AUTO_APPLIED_BANNER}**",
        "",
        f"Generated: {generated_at}",
        "",
        "## Sample size caveat",
        "",
        _sample_size_caveat(result),
        "",
        "## Cross-validated metrics",
        "",
        f"- Mean AUC: {result.mean_auc:.3f} (std {result.std_auc:.3f})" if result.mean_auc is not None else "- Mean AUC: not computable (a fold had only one class present)",
        f"- Mean recall: {result.mean_recall:.3f}",
        f"- Folds: {len(result.fold_metrics)}",
        "",
        "| fold | AUC | recall | TN | FP | FN | TP |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, f in enumerate(result.fold_metrics):
        auc_str = f"{f.auc:.3f}" if f.auc is not None else "n/a"
        lines.append(f"| {i} | {auc_str} | {f.recall:.3f} | {f.tn} | {f.fp} | {f.fn} | {f.tp} |")

    lines += [
        "",
        "## Current vs. proposed weights",
        "",
        "| factor | current weight | proposed weight | availability % |",
        "|---|---|---|---|",
    ]
    for name in result.current_weights:
        excluded_note = " *(EXCLUDED from fit -- see below)*" if name in result.excluded_factors else ""
        lines.append(
            f"| {name} | {result.current_weights[name]:.3f} | {result.proposed_weights[name]:.3f}{excluded_note} | "
            f"{result.availability_pct[name]:.0f}% |"
        )

    if result.excluded_factors:
        lines += [
            "",
            "## Excluded factors",
            "",
            "The following factor(s) were deliberately excluded from this fit -- `proposed weight` above is "
            "forced to `0.000` for them, not a model-computed near-zero coefficient. Their current weight's "
            "share of the total budget was redistributed across the remaining, fitted factors rather than "
            "silently dropped. See `metadata.exclusion_reason` below for why.",
            "",
        ]
        for name in result.excluded_factors:
            lines.append(f"- `{name}` (availability {result.availability_pct[name]:.0f}%, current weight {result.current_weights[name]:.3f})")

    lines += ["", "## Metadata", "", "```json", json.dumps(metadata, indent=2), "```", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return json_path, md_path
