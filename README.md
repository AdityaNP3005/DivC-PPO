# DivC-PPO

Code for the paper

> **DivC-PPO: Cartesian-Aligned Credit Assignment for Precision Vision-Guided End-Effector Positioning**
> Aditya Nugraha Putra, Van-Linh Nguyen. National Chung Cheng University.
> Project page: <https://divcppo.vercel.app>

DivC-PPO gives each Cartesian axis its own reward stream, advantage, and clipped probability ratio
inside PPO. One critic value serves as the baseline for every stream, and the per-axis clipped
surrogates are summed into the policy loss. The task is UR10e end-effector positioning in Isaac Lab:
- The actor and critic observe only a 12-D vector of wrist-camera YOLO11n detection features and proprioception.
- The action is a Cartesian XYZ increment, clipped to [-1, 1], scaled by 15 mm, and converted to joint targets by damped-least-squares inverse kinematics.
- Training rewards are computed from the simulator state. DivC-PPO copies the five shared reward terms into all three
  streams, so PPO, the per-axis-ratio control, and the RL baselines weight them 3x (`SHARED_TERM_SCALE`, [docs/REWARD_DESIGN.md](docs/REWARD_DESIGN.md)).

Nominal evaluation (5 seeds, 1,024 episodes each, mean ± sample SD over seeds):

| Method | 3-D error (mm) | Stable success (%) | Near-target failure (%) | Time (s) |
|---|---:|---:|---:|---:|
| **DivC-PPO** | **0.338 ± 0.055** | **100.00 ± 0.00** | **0.00 ± 0.00** | 1.56 ± 0.04 |
| TRPO | 0.801 ± 0.258 | 74.45 ± 20.92 | 25.55 ± 20.92 | 1.71 ± 0.09 |
| PPO | 1.135 ± 0.437 | 56.37 ± 28.13 | 42.68 ± 26.90 | 2.15 ± 0.29 |
| A2C | 19.224 ± 26.490 | 36.80 ± 39.15 | 25.84 ± 26.56 | 1.65 ± 0.15 (3 seeds) |
| SAC | 0.428 ± 0.150 | 99.22 ± 1.75 | 0.78 ± 1.75 | **1.54 ± 0.05** |
| TD3 | 0.829 ± 0.494 | 80.41 ± 25.46 | 17.68 ± 21.89 | 1.63 ± 0.08 |
| P-IBVS (classical reference) | 0.256 ± 0.001 | 100.00 ± 0.00 | 0.00 ± 0.00 | 1.52 ± 0.00 |

Best RL values in bold.

## Requirements

- Isaac Sim 5.1.0 and Isaac Lab 2.3.2.
- The Python packages in `requirements.txt`, installed into the Isaac Lab Python environment:
  ```bash
  isaaclab.sh -p -m pip install -r requirements.txt
  ```

The paper runs used Python 3.11.13, PyTorch 2.7.0+cu128 (bundled with Isaac Sim),
Stable-Baselines3 2.7.1, Gymnasium 1.2.3, and NumPy 1.26.0. The scene, the target object, and the
fine-tuned YOLO11n detector are in `assets/`.

## Training, evaluation, and demo playback

Run from the repository root. Here `isaaclab.sh` is the Isaac Lab launcher (`./isaaclab.sh` in an
Isaac Lab checkout; for containerized Isaac Sim runs, use `ISAACLAB_SH=./tools/docker_isaaclab.sh`,
documented in [docs/REPRODUCE.md](docs/REPRODUCE.md)). A preset from `config/experiment.py` is
exported as environment variables before each run. `GPU=<index>` selects the GPU (default `0`).

```bash
export $(python3 -m config.experiment method divc-ppo)        # or: method ppo
SEED=42 isaaclab.sh -p train_ur10e.py --headless

export $(python3 -m config.experiment condition ood_r0.14)    # or: nominal, noise_0.0005, scale_0.030, ...
isaaclab.sh -p evaluate.py --checkpoint logs/sb3/Isaac-UR10e-DivC-Reach-v0/<run>/model.zip \
    --seed 42 --out results/eval/divc-ppo_seed42/ood_r0.14
```

To record wrist-camera demo videos (`camera.mp4` and `camera_det.mp4`) from any checkpoint using the
same observation pipeline and batched detector as `evaluate.py`:

```bash
isaaclab.sh -p play.py --checkpoint logs/sb3/Isaac-UR10e-DivC-Reach-v0/<run>/model.zip \
    --episodes 5 --out play_outputs/demo
```

A training run requests 1M environment steps over 128 parallel environments and completes after 31
rollouts of 256 steps (1,015,808 steps). Batched GPU detection postprocessing keeps each training
run to roughly 18–20 minutes on a workstation GPU (versus ~72 minutes with the original per-image
postprocessing, while shifting box centers by at most 3e-5 px). Models and TensorBoard logs are
written to `logs/sb3/Isaac-UR10e-DivC-Reach-v0/<timestamp>_.../`. The evaluator writes
`inference_metrics.json` and `inference_records.npz` to `--out`.

## Reproducing the paper

Full instructions, Docker setup, and smoke-test commands are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

```bash
python3 tools/reproduce.py --dry-run    # list the 25 trainings and 185 evaluations
python3 tools/reproduce.py              # run them; finished steps are skipped on restart
python3 tools/tables.py results         # PPO, DivC-PPO, and ablation numbers -> results/tables.md
python3 tools/figures.py results        # PPO, DivC-PPO, and ablation plots -> results/*.pdf
```

`tools/reproduce.py` invokes each step via `$ISAACLAB_SH -p` (default: `isaaclab.sh` on `PATH`).
`config/experiment.py` defines the presets across seeds `42, 44, 46, 48, 50`:

| Preset | Paper | Setting |
|---|---|---|
| `method ppo` | Table III / IV | joint advantage and ratio, summed reward with shared terms 3x |
| `method divc-ppo --control shared-ratio` | Table IV | per-axis rewards and advantages, one joint ratio |
| `method ppo --control per-axis-ratio` | Table IV | scalar advantage, per-axis probability ratios, shared terms 3x (`experiments/per_axis_ratio/train.py`) |
| `method divc-ppo` | Table III / IV | per-axis reward streams, advantages, and ratios |
| `method divc-ppo --control scrambled` | Table IV | X stream receives Y reward, Y receives Z, Z receives X |
| `method divc-ppo` with `SCALAR_CRITIC=0` | Table IV | three-head critic control (one value head per stream, +130 critic parameters) |
| `condition nominal` | Table III, Fig. 3 | object within ±4 cm, 1,024 episodes |
| `condition noise_<σ>` | Table V, Fig. 5a | Gaussian noise on the bounding-box center, σ × 640 px |
| `condition ood_r<r>` | Table V, Fig. 5b | object at radius r (m) from the nominal point |
| `condition scale_<s>` | Table V, Fig. 5c | action scale s (m) instead of 0.015 (20–40 mm) |

Optional supplementary flags on `config.experiment method` and `tools/reproduce.py` enable the
privileged critic (`--asymmetric-critic`) and vision-based reward (`--reward-source vision`)
variants; neither is used in the main paper tables.

Both main methods share the same symmetric critic, reward terms (`config/rewards_weights.py`,
[docs/REWARD_DESIGN.md](docs/REWARD_DESIGN.md)), and PPO hyperparameters (`config/training.py`).
Isaac Sim physics and rendering are not bitwise deterministic, so retrained models differ slightly
from ours; expect results within the cross-seed spread reported in the paper.

## Baselines

A2C, TRPO, SAC, and TD3 train on the PPO preset, so the observation, action, reward terms (shared terms 3x),
128 environments, and 1,015,808 steps are the same. They use the PPO network, [128, 64] with tanh. Every setting is in
`experiments/baselines/algos.py`, and settings not listed there keep the Stable-Baselines3 2.7.1 defaults.

```bash
export $(python3 -m config.experiment method ppo)
SEED=42 isaaclab.sh -p experiments/baselines/train.py --algo sac --headless    # or: a2c, trpo, td3

export $(python3 -m config.experiment condition nominal)
isaaclab.sh -p experiments/baselines/eval.py --checkpoint logs/sb3/Isaac-UR10e-DivC-Reach-v0/<run>/model.zip \
    --seed 42 --out results/eval/sac_seed42/nominal
python3 experiments/baselines/summarize.py results
```

| On-policy | PPO / DivC-PPO | TRPO | A2C |
|---|---:|---:|---:|
| Learning rate | 2e-4 | 2e-4 (critic) | 7e-4 |
| Rollout length per env | 256 | 256 | 5 |
| Minibatch size | 2,048 | 2,048 | full rollout |
| Epochs | 5 | 10 (critic) | 1 |
| Discount / GAE λ | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 |
| Entropy / value weight | 0.005 / 0.5 | – | 0.005 / 0.5 |
| Max grad norm | 1.0 | – | 1.0 |
| Trust region | clip range 0.2 | target KL 0.01, 15 CG steps, 10 line-search steps | – |
| Initial log std | -1.0 | -1.0 | -1.0 |
| Reward scaling | running σ, clip ±10 | running σ, clip ±10 | running σ, clip ±10 |

| Off-policy | SAC | TD3 |
|---|---:|---:|
| Learning rate | 3e-4 | 3e-4 |
| Replay buffer | 500,000 | 500,000 |
| Learning starts (env steps) | 12,800 | 12,800 |
| Batch size | 256 | 256 |
| Gradient steps per vectorized step | 16 | 16 |
| Discount / τ | 0.99 / 0.005 | 0.99 / 0.005 |
| Exploration | automatic entropy weight | Gaussian noise, σ = 0.1 |
| Policy delay | – | 2 |
| Target policy noise / clip | – | 0.2 / 0.5 |
| Reward scaling | fixed σ = 184, clip ±10 | fixed σ = 184, clip ±10 |

P-IBVS needs no training. `experiments/baselines/pibvs.json` holds the interaction matrix measured in simulation
(`probe.py`), the gains (0.2, 0.2, 0.5) for X, Y, and Z, and the calibrated target setpoint. Its checkpoint is built with
`python experiments/baselines/pibvs.py make experiments/baselines/pibvs.json <run_dir> <PPO run>/params/agent.yaml`.

## Repository layout

```
assets/                      Isaac stage USD, target object USD, camera intrinsics, YOLO11n weights
config/                      experiment presets (experiment.py), task, rewards, PPO and camera settings
docs/                        REWARD_DESIGN.md, REPRODUCE.md
experiments/baselines/       A2C, TRPO, SAC, TD3, and P-IBVS training, evaluation, and tables
experiments/per_axis_ratio/  scalar-advantage + per-axis-ratio mechanism control entrypoint
rl_env/env/                  Isaac Lab scene, observations, rewards, events
rl_env/perception/           batched YOLO detection cache and observation terms
rl_env/policy/               DivC-PPO learner (divc_ppo.py), per-axis reward split (axis_rewards.py)
rl_env/control/              Cartesian action, damped-least-squares IK, object placement
training/                    model construction, reward normalization, callbacks
evaluation/                  deterministic parallel validation and metrics
tests/                       unit tests (no GPU or Isaac runtime required)
tools/                       reproduce.py, tables.py, figures.py, docker_isaaclab.sh
train_ur10e.py               training entry point
evaluate.py                  evaluation entry point
play.py                      lightweight single-env demo video player
```

## Citation

```bibtex
@inproceedings{putra2026divcppo,
  title  = {DivC-PPO: Cartesian-Aligned Credit Assignment for
            Precision Vision-Guided End-Effector Positioning},
  author = {Putra, Aditya Nugraha and Nguyen, Van-Linh},
  year   = {2026},
  note   = {To appear}
}
```

## License

MIT, see [LICENSE](LICENSE).
