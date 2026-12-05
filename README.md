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
- Training rewards are computed from the simulator state.

| Nominal evaluation (5 seeds, 1,024 episodes each) | PPO | DivC-PPO |
|---|---:|---:|
| 3-D error (mm) | 1.315 ± 0.230 | **0.339 ± 0.056** |
| Stable success (%) | 51.13 ± 8.76 | **99.98 ± 0.04** |
| Near-target failure (%) | 43.63 ± 6.74 | **0.02 ± 0.04** |
| Time to stable success (s) | 2.17 ± 0.20 | **1.57 ± 0.03** |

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
python3 tools/tables.py results         # Tables III-V and Section IV-B/E summaries -> results/tables.md
python3 tools/figures.py results        # Figs. 3, 4, and 6 -> results/*.pdf
```

`tools/reproduce.py` invokes each step via `$ISAACLAB_SH -p` (default: `isaaclab.sh` on `PATH`).
`config/experiment.py` defines the presets across seeds `42, 44, 46, 48, 50`:

| Preset | Paper | Setting |
|---|---|---|
| `method ppo` | Table III / IV | joint advantage and ratio, summed reward |
| `method divc-ppo --control shared-ratio` | Table IV | per-axis rewards and advantages, one joint ratio |
| `method ppo --control per-axis-ratio` | Table IV | scalar advantage, per-axis probability ratios (`experiments/per_axis_ratio/train.py`) |
| `method divc-ppo` | Table III / IV | per-axis reward streams, advantages, and ratios |
| `method divc-ppo --control scrambled` | Table IV | X stream receives Y reward, Y receives Z, Z receives X |
| `method divc-ppo` with `SCALAR_CRITIC=0` | Table IV | three-head critic control (one value head per stream, +130 critic parameters) |
| `condition nominal` | Table III, Fig. 3 | object within ±4 cm, 1,024 episodes |
| `condition noise_<σ>` | Table V, Fig. 6a | Gaussian noise on the bounding-box center, σ × 640 px |
| `condition ood_r<r>` | Table V, Fig. 6b | object at radius r (m) from the nominal point |
| `condition scale_<s>` | Table V, Fig. 6c | action scale s (m) instead of 0.015 (20–40 mm) |

Optional supplementary flags on `config.experiment method` and `tools/reproduce.py` enable the
privileged critic (`--asymmetric-critic`) and vision-based reward (`--reward-source vision`)
variants; neither is used in the main paper tables.

Both main methods share the same symmetric critic, reward terms (`config/rewards_weights.py`,
[docs/REWARD_DESIGN.md](docs/REWARD_DESIGN.md)), and PPO hyperparameters (`config/training.py`).
Isaac Sim physics and rendering are not bitwise deterministic, so retrained models differ slightly
from ours; expect results within the cross-seed spread reported in the paper.

## Repository layout

```
assets/                      Isaac stage USD, target object USD, camera intrinsics, YOLO11n weights
config/                      experiment presets (experiment.py), task, rewards, PPO and camera settings
docs/                        REWARD_DESIGN.md, REPRODUCE.md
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
