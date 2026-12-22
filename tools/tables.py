"""Paper Tables III-V and prose/in-box diagnostics from tools/reproduce.py outputs (host-side, numpy only).

Reads <results>/eval/<run>_seed<seed>/<condition>/inference_metrics.json (and inference_records.npz when present),
where <run> is ppo, per-axis-ratio, shared-ratio, divc-ppo, or scrambled. Every cell reports mean ± sample SD
across seeds (ddof=1), matching the paper tables.

    python3 tools/tables.py [results]          # writes <results>/tables.md and prints it
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

RUNS = {
    "ppo": "PPO",
    "per-axis-ratio": "Scalar advantage + per-axis ratio",
    "shared-ratio": "Shared-ratio control",
    "divc-ppo": "DivC-PPO",
    "scrambled": "Scrambled mapping",
}
FAMILIES = (
    ("noise_", "Noise (px)", lambda v: f"{float(v) * 640:.3g}"),
    ("ood_r", "Radius (cm)", lambda v: f"{float(v) * 100:.0f}"),
    ("scale_", "Scale (mm)", lambda v: f"{float(v) * 1000:.0f}"),
)
DIAG_CONDITIONS = (
    ("nominal", "Nominal"),
    ("noise_0.0015", "Noise 0.96 px"),
    ("scale_0.030", "Scale 30 mm"),
)


def load(results: Path | str):
    """{(run, condition): {seed: (metrics_dict, npz_path_or_none)}} for complete validations."""
    cells = {}
    for path in sorted(Path(results).glob("eval/*_seed*/*/inference_metrics.json")):
        run, seed = path.parent.parent.name.rsplit("_seed", 1)
        m = json.loads(path.read_text())
        if m.get("validation_complete"):
            npz = path.with_name("inference_records.npz")
            cells.setdefault((run, path.parent.name), {})[int(seed)] = (
                m["inference_deterministic"],
                npz if npz.is_file() else None,
            )
    return cells


def per_seed(cell: dict) -> np.ndarray:
    """Per-seed (3-D error mm, stable success %, near-target failure %, time to stable success s)."""
    rows = []
    for seed in sorted(cell):
        d, _ = cell[seed]
        rows.append(
            (
                d["norm_mm"]["mean"],
                100.0 * d["success_rate"],
                100.0 * d["near_fail_rate"],
                d["steps_to_stay20"]["mean"] * d["control_dt_s"],
            )
        )
    return np.array(rows, dtype=np.float64)


def pm(values: np.ndarray, digits: int) -> str:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return "–"
    sd = f" ± {np.std(finite, ddof=1):.{digits}f}" if len(finite) > 1 else ""
    return f"{np.mean(finite):.{digits}f}{sd}"


def table_iii(cells: dict) -> list[str]:
    lines = [
        "Table III. Nominal positioning performance",
        "",
        "| Metric | PPO | DivC-PPO |",
        "|---|---:|---:|",
    ]
    data = {run: per_seed(cells[(run, "nominal")]) for run in ("ppo", "divc-ppo") if (run, "nominal") in cells}
    metrics = (
        ("3-D error (mm)", 3),
        ("Stable success (%)", 2),
        ("Near-target failure (%)", 2),
        ("Time to stable success (s)", 2),
    )
    for i, (name, digits) in enumerate(metrics):
        row = " | ".join(pm(data[r][:, i], digits) if r in data else "–" for r in ("ppo", "divc-ppo"))
        lines.append(f"| {name} | {row} |")
    return lines


def table_iv(cells: dict) -> list[str]:
    lines = [
        "Table IV. Mechanism controls (nominal)",
        "",
        "| Variant | 3-D error (mm) | Stable success (%) |",
        "|---|---:|---:|",
    ]
    for run in ("ppo", "per-axis-ratio", "shared-ratio", "divc-ppo", "scrambled"):
        if (run, "nominal") in cells:
            d = per_seed(cells[(run, "nominal")])
            lines.append(f"| {RUNS[run]} | {pm(d[:, 0], 3)} | {pm(d[:, 1], 2)} |")
    return lines


def table_v(cells: dict) -> list[str]:
    lines = [
        "Table V. Robustness to deployment perturbations (mean ± SD over seeds)",
        "",
        "| Condition | Level | PPO error (mm) | PPO success (%) | DivC-PPO error (mm) | DivC-PPO success (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    conditions = sorted({c for (_, c) in cells if c != "nominal"})
    for prefix, name, level in FAMILIES:
        for cond in sorted((c for c in conditions if c.startswith(prefix)), key=lambda c: float(c[len(prefix) :])):
            row = []
            for run in ("ppo", "divc-ppo"):
                d = per_seed(cells[(run, cond)]) if (run, cond) in cells else None
                row += ["–", "–"] if d is None else [pm(d[:, 0], 3), pm(d[:, 1], 1)]
            lines.append(f"| {name} | {level(cond[len(prefix) :])} | " + " | ".join(row) + " |")
    return lines


def nominal_prose_stats(cells: dict) -> list[str]:
    """Pooled nominal statistics cited in Section IV-B (median, >1 mm count, X-Y bias/spread)."""
    lines = [
        "Section IV-B. Pooled nominal diagnostics",
        "",
        "| Method | Episodes | Median 3-D (mm) | > 1 mm | Failed stay | Bias X (mm) | Bias Y (mm) | Spread X/Y SD (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    found = False
    for run in ("ppo", "divc-ppo"):
        cell = cells.get((run, "nominal"))
        if not cell:
            continue
        npzs = [npz for _, (_, npz) in sorted(cell.items()) if npz is not None]
        if not npzs:
            continue
        found = True
        recs = [np.load(p) for p in npzs]
        norm = np.concatenate([r["norm_mm"] for r in recs])
        ex = np.concatenate([r["ex_mm"] for r in recs])
        ey = np.concatenate([r["ey_mm"] for r in recs])
        succ = np.concatenate([r["succ"] for r in recs])
        gt1 = int((norm > 1.0).sum())
        fail = int((succ < 0.5).sum())
        lines.append(
            f"| {RUNS[run]} | {len(norm)} | {np.median(norm):.2f} | {gt1} | {fail} | "
            f"{ex.mean():+.2f} | {ey.mean():+.2f} | {ex.std():.2f} / {ey.std():.2f} |"
        )
    return lines if found else []


def inbox_action_diagnostics(cells: dict) -> list[str]:
    """Section IV-E diagnostic: RMS |Delta a| inside the 1 mm box (dact_rms_hold) and DivC/PPO ratio."""
    lines = [
        "Section IV-E. In-box action change RMS |Delta a| (dact_rms_hold)",
        "",
        "| Condition | PPO | DivC-PPO | Ratio (DivC / PPO) |",
        "|---|---:|---:|---:|",
    ]
    rows_added = 0
    for cond, label in DIAG_CONDITIONS:
        vals = {}
        for run in ("ppo", "divc-ppo"):
            cell = cells.get((run, cond))
            if not cell:
                continue
            per = []
            for seed in sorted(cell):
                d, _ = cell[seed]
                stat = d.get("dact_rms_hold")
                if isinstance(stat, dict) and stat.get("mean") is not None and np.isfinite(stat["mean"]):
                    per.append(float(stat["mean"]))
            if per:
                vals[run] = np.array(per, dtype=np.float64)
        if not vals:
            continue
        rows_added += 1
        p_str = f"{vals['ppo'].mean():.3f}" if "ppo" in vals else "–"
        d_str = f"{vals['divc-ppo'].mean():.3f}" if "divc-ppo" in vals else "–"
        if "ppo" in vals and "divc-ppo" in vals and vals["ppo"].mean() > 0:
            ratio = f"{vals['divc-ppo'].mean() / vals['ppo'].mean():.2f}x"
        else:
            ratio = "–"
        lines.append(f"| {label} | {p_str} | {d_str} | {ratio} |")
    return lines if rows_added else []


def render(results: Path | str = "results") -> str:
    cells = load(results)
    if not cells:
        raise SystemExit(f"No complete inference_metrics.json under {results}/eval")
    sections = [table_iii(cells), table_iv(cells), table_v(cells)]
    prose = nominal_prose_stats(cells)
    if prose:
        sections.append(prose)
    diag = inbox_action_diagnostics(cells)
    if diag:
        sections.append(diag)
    return "\n\n".join("\n".join(s) for s in sections) + "\n"


def main(results: str = "results") -> None:
    text = render(results)
    (Path(results) / "tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
