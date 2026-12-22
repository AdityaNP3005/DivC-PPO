# Reproducing the Paper

This guide covers the PPO, DivC-PPO, and ablation results in Tables III–V and Figs. 3–5 of the paper using `tools/reproduce.py`, `tools/tables.py`, and `tools/figures.py`.

## 1. Environment setup

### Option A: Local Isaac Lab installation

Install the Python dependencies into your Isaac Lab Python environment and ensure `isaaclab.sh` is
on `PATH` (or export `ISAACLAB_SH=/path/to/IsaacLab/isaaclab.sh`):

```bash
isaaclab.sh -p -m pip install -r requirements.txt
```

### Option B: Containerized Isaac Sim (`tools/docker_isaaclab.sh`)

If you run Isaac Sim 5.1.0 inside Docker with an external Isaac Lab checkout and Python venv, point
`ISAAC_HOST_ROOT` to the directory containing `storage/IsaacLab` and
`storage/venv/lib/python3.11/site-packages`:

```bash
export ISAAC_HOST_ROOT=/path/to/isaac-deps
export ISAACLAB_SH=./tools/docker_isaaclab.sh
export GPU=0
```

You can optionally save `ISAAC_HOST_ROOT=...` in a gitignored `.env.local` file at the repository
root so `tools/docker_isaaclab.sh` loads it automatically.

## 2. Quick verification (unit tests & smoke run)

Run the offline unit test suite (requires only the Python environment with PyTorch, SB3, Gymnasium,
Matplotlib, and Ultralytics; no GPU or Isaac Sim GUI needed):

```bash
for t in tests/test_*.py; do
    ISAAC_GPU_NEED_MIB=0 ${ISAACLAB_SH:-isaaclab.sh} -p "$t"
done
```

Inspect the full reproduction schedule (25 trainings + 185 evaluations) without launching Isaac Sim:

```bash
python3 tools/reproduce.py --dry-run
```

Run a tiny end-to-end GPU pipeline smoke check (1 seed, 64 steps per variant, 2 episodes on nominal
plus one sample condition from each perturbation family, writing to `results_smoke/`):

```bash
python3 tools/reproduce.py --smoke --results results_smoke
python3 tools/tables.py results_smoke
python3 tools/figures.py results_smoke
```

Smoke runs verify wiring, checkpoint loading, TensorBoard logging (including the
`train/per_axis_ratio_control` marker), and table/figure generation; they do not produce paper
numbers.

## 3. Full paper reproduction

The full benchmark trains 5 variants across 5 seeds (`42, 44, 46, 48, 50`) for 1,015,808 environment
steps (128 parallel environments, 31 rollouts × 256 steps) and evaluates every trained checkpoint:

| Run preset | Seeds | Nominal eval (1,024 ep) | Perturbation evals (16 × 128 ep) |
|---|---:|---:|---:|
| `ppo` | 5 | 5 | 80 |
| `shared-ratio` | 5 | 5 | — |
| `per-axis-ratio` | 5 | 5 | — |
| `divc-ppo` | 5 | 5 | 80 |
| `scrambled` | 5 | 5 | — |
| **Total** | **25 trainings** | **25 nominal** | **160 perturbed (185 evals total)** |

The fourth mechanism control in Table IV (`three-head critic`) runs the `divc-ppo` preset with `SCALAR_CRITIC=0` across the same five seeds and nominal evaluation.

Launch the full pipeline (finished trainings and completed evaluations are skipped automatically on
restart):

```bash
GPU=0 python3 tools/reproduce.py --results results
```

You can also split work across GPUs or subsets of seeds/variants:

```bash
# Example: run two subsets concurrently on separate GPUs
GPU=0 python3 tools/reproduce.py --runs ppo divc-ppo --results results
GPU=1 python3 tools/reproduce.py --runs per-axis-ratio shared-ratio scrambled --results results
```

At ~18–20 minutes per training run and ~1–2 minutes per evaluation on a modern workstation GPU,
the 25 trainings take ~8 hours and the 185 evaluations take ~4–5 hours on a single GPU.

## 4. Generating tables and figures

Once `results/runs.json` and `results/eval/` are populated:

```bash
python3 tools/tables.py results
python3 tools/figures.py results
```

Outputs written to `results/`:
- `tables.md`:
  - **Table III** — Nominal positioning performance (`PPO` vs `DivC-PPO`, mean ± SD over seeds).
  - **Table IV** — Mechanism controls (`PPO`, `shared-ratio`, `per-axis-ratio`, `DivC-PPO`, `scrambled`, plus the `SCALAR_CRITIC=0` three-head critic control).
  - **Table V** — Robustness across all 16 perturbation levels (6 noise levels in px, 5 OOD radii in cm, 5 action scales in mm; mean ± SD over seeds).
  - **Section IV-B diagnostics** — Pooled nominal median error, episodes > 1 mm, failed stays, X/Y bias, and X/Y spread.
  - **In-box action diagnostics** (section "IV-E" in the file) — In-box action-change RMS (`dact_rms_hold`) on nominal, 0.96 px noise, and 30 mm action scale, plus DivC-PPO / PPO ratios.
- `fig3_eval_error.pdf` — Nominal error CDF and final X–Y scatter.
- `fig4_training.pdf` — Training 3-D error and episode return curves.
- `fig5_robustness.pdf` — Stable success under bounding-box noise, OOD radius, and action-scale mismatch (Paper Fig. 5).

## 5. Demo video playback

To visually inspect any trained checkpoint (1 environment, deterministic policy, wrist-camera raw
and detection-overlay MP4s):

```bash
${ISAACLAB_SH:-isaaclab.sh} -p play.py \
    --checkpoint logs/sb3/Isaac-UR10e-DivC-Reach-v0/<run>/model.zip \
    --episodes 5 --out play_outputs/demo
```

Official benchmark numbers should always be collected with `evaluate.py` (128 parallel environments,
≥1,000 episodes).

## 6. Reproducibility note

Isaac Sim physics and RTX rendering are not bitwise deterministic across runs or hardware. Retrained
models will therefore differ slightly per seed, while aggregate statistics remain within the
cross-seed variance reported in the paper.
