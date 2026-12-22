"""Comparison-baseline tables from the validator outputs (host-side, numpy only), reusing tools/tables.py.

Reads <results>/eval/<run>_seed<seed>/<condition>/inference_metrics.json for the paper runs (ppo, divc-ppo) and the
baselines, and writes <results>/tables_baselines.md: nominal mean ± sample SD (ddof=1) with the seed count, the
per-seed nominal rows, and robustness rows for every run evaluated under perturbations.

    python3 experiments/baselines/summarize.py [results]
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.tables import FAMILIES, load, per_seed, pm  # noqa: E402

RUNS = {"pibvs_taught": "P-IBVS", "a2c": "A2C", "trpo": "TRPO", "ppo": "PPO", "sac": "SAC", "sac-sb3net": "SAC (SB3 net)",
        "td3": "TD3", "td3-sb3net": "TD3 (SB3 net)", "divc-ppo": "DivC-PPO"}
COLS = (("3-D error (mm)", 3), ("Stable success (%)", 2), ("Near-target failure (%)", 2), ("Time to stable (s)", 2))


def render(results: Path | str = "results") -> str:
    cells = load(results)
    runs = [r for r in RUNS if (r, "nominal") in cells]
    lines = ["Nominal, mean ± SD over seeds", "", "| Method | Seeds | " + " | ".join(c for c, _ in COLS) + " |",
             "|---|---:|" + "---:|" * len(COLS)]
    for run in runs:
        d = per_seed(cells[(run, "nominal")])
        lines.append(f"| {RUNS[run]} | {len(d)} | " + " | ".join(pm(d[:, i], k) for i, (_, k) in enumerate(COLS)) + " |")
    lines += ["", "Nominal per seed: 3-D error (mm) / stable success (%)", "",
              "| Method | " + " | ".join(str(s) for s in (42, 44, 46, 48, 50)) + " |", "|---|" + "---:|" * 5]
    for run in runs:
        cell = cells[(run, "nominal")]
        row = [f"{cell[s][0]['norm_mm']['mean']:.3f} / {100 * cell[s][0]['success_rate']:.2f}" if s in cell else "–"
               for s in (42, 44, 46, 48, 50)]
        lines.append(f"| {RUNS[run]} | " + " | ".join(row) + " |")
    robust = [r for r in runs if any(c != "nominal" for (rr, c) in cells if rr == r)]
    if robust:
        lines += ["", "Robustness: 3-D error (mm) / stable success (%)", "",
                  "| Condition | Level | " + " | ".join(RUNS[r] for r in robust) + " |", "|---|---:|" + "---:|" * len(robust)]
        conditions = sorted({c for (_, c) in cells if c != "nominal"})
        for prefix, name, level in FAMILIES:
            for cond in sorted((c for c in conditions if c.startswith(prefix)), key=lambda c: float(c[len(prefix):])):
                row = []
                for run in robust:
                    d = per_seed(cells[(run, cond)]) if (run, cond) in cells else None
                    row.append("–" if d is None else f"{pm(d[:, 0], 3)} / {pm(d[:, 1], 1)}")
                lines.append(f"| {name} | {level(cond[len(prefix):])} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    text = render(results)
    (results / "tables_baselines.md").write_text(text)
    print(text)
