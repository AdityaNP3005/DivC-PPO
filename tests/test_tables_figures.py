"""Unit tests for tools/tables.py and tools/figures.py using a synthetic 5-seed fixture.

Verifies:
- Table III (nominal 5-seed mean ± SD),
- Table IV (all 5 paper variants including scalar-advantage + per-axis-ratio),
- Table V (mean ± SD and action scale in mm),
- Section IV-B pooled nominal diagnostics (median, >1 mm, X-Y bias/spread),
- Section IV-E in-box action fluctuation diagnostic (dact_rms_hold and DivC/PPO ratio),
- Figs. 3 and 5 PDF generation (and Fig. 4 skip/plot behavior).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.experiment import ACTION_SCALES_M, NOISE_STD, RADII_M, SEEDS  # noqa: E402
from tools import figures, tables  # noqa: E402


def _write_cell(out_dir: Path, norm_mean: float, succ: float, near: float, steps: float, dact_hold: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "validation_complete": True,
        "inference_deterministic": {
            "norm_mm": {"mean": norm_mean},
            "success_rate": succ,
            "near_fail_rate": near,
            "steps_to_stay20": {"mean": steps},
            "control_dt_s": 1.0 / 30.0,
            "dact_rms_hold": {"mean": dact_hold},
        },
    }
    (out_dir / "inference_metrics.json").write_text(json.dumps(metrics))
    rng = np.random.default_rng(0)
    n = 20
    ex = rng.normal(0.3 if norm_mean > 0.8 else 0.0, 0.2, n)
    ey = rng.normal(-0.15 if norm_mean > 0.8 else 0.0, 0.2, n)
    norm = np.full(n, norm_mean)
    np.savez(
        out_dir / "inference_records.npz",
        norm_mm=norm,
        ex_mm=ex,
        ey_mm=ey,
        succ=np.where(np.arange(n) < int(round(succ * n)), 1.0, 0.0),
    )


def test_tables_and_figures():
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "results"
        # Populate all 5 seeds x 5 Table IV variants at nominal
        spec = {
            "ppo": (1.30, 0.50, 0.44, 65.0, 0.037),
            "per-axis-ratio": (0.90, 0.72, 0.20, 58.0, 0.039),
            "shared-ratio": (0.67, 0.92, 0.08, 52.0, 0.040),
            "divc-ppo": (0.34, 1.00, 0.00, 47.0, 0.041),
            "scrambled": (175.0, 0.00, 0.00, float("nan"), float("nan")),
        }
        for i, seed in enumerate(SEEDS):
            delta = (i - 2) * 0.02
            for run, (err, suc, nf, st, da) in spec.items():
                _write_cell(res / "eval" / f"{run}_seed{seed}" / "nominal", err + delta, suc, nf, st, da)
            # Perturbations for ppo and divc-ppo
            for cond in (
                [f"noise_{s}" for s in NOISE_STD]
                + [f"ood_r{r}" for r in RADII_M]
                + [f"scale_{a}" for a in ACTION_SCALES_M]
            ):
                dact_p = 0.104 if cond == "noise_0.0015" else (0.081 if cond == "scale_0.030" else 0.05)
                dact_d = 0.185 if cond == "noise_0.0015" else (0.313 if cond == "scale_0.030" else 0.06)
                _write_cell(res / "eval" / f"ppo_seed{seed}" / cond, 1.4 + delta, 0.35 + 0.01 * i, 0.4, 60.0, dact_p)
                _write_cell(res / "eval" / f"divc-ppo_seed{seed}" / cond, 0.8 + delta, 0.70 + 0.01 * i, 0.2, 50.0, dact_d)

        tables.main(str(res))
        md = (res / "tables.md").read_text()
        assert "Table III." in md and "Table IV." in md and "Table V." in md
        assert "Scalar advantage + per-axis ratio" in md
        assert "| Scale (mm) | 20 |" in md and "| Scale (mm) | 40 |" in md
        assert "±" in md.split("Table V.")[1]  # Table V must include ± SD
        assert "Section IV-B. Pooled nominal diagnostics" in md
        assert "Section IV-E. In-box action change" in md
        assert "1.78x" in md and "3.86x" in md, md

        figures.fig3(res)
        figures.fig4(res)  # no runs.json -> skips cleanly without crashing
        figures.fig5(res)
        assert (res / "fig3_eval_error.pdf").stat().st_size > 1000
        assert (res / "fig5_robustness.pdf").stat().st_size > 1000
    print("test_tables_figures OK")


if __name__ == "__main__":
    test_tables_and_figures()
