"""Paper presets: methods, mechanism controls, supplementary variants, and evaluation conditions.

Default presets match the paper setup (symmetric critic, simulator-state GT training reward, 5 seeds: 42, 44, 46,
48, 50). Supplementary options (`--asymmetric-critic`, `--reward-source vision`) reproduce the supplementary critic
and reward variants without changing core defaults.

    export $(python3 -m config.experiment method divc-ppo)
    export $(python3 -m config.experiment method ppo --control per-axis-ratio)
    export $(python3 -m config.experiment method divc-ppo --control shared-ratio)
    export $(python3 -m config.experiment condition noise_0.0005)
"""

PROTOCOL = "divc_ppo_paper"
SEEDS = (42, 44, 46, 48, 50)

COMMON_ENV = {
    "RL_CONTROL_MODE": "cartesian",
    "PPO_HEAD": "single",
    "ASYMMETRIC_CRITIC": "0",
    "SCALAR_CRITIC": "1",
    "REWARD_ERROR_SOURCE": "gt",
    "DIVC_REWARD_UNITS": "legacy_rate",
    "PPO_REWARD_UNITS": "legacy_rate",
    "DECOMPOSED_AXIS_WEIGHTS": "1,1,1",
    "SHARED_RATIO": "0",
    "AXIS_CREDIT_PERMUTATION": "none",
    "ABLATION_PROTOCOL": PROTOCOL,
}

# Paper methods: name -> (symmetric arm id, asymmetric arm id, per-axis credit flag)
METHODS = {
    "ppo": (1, 4, False),
    "divc-ppo": (3, 7, True),
}

# Mechanism controls (Table IV, 2x2 credit design + scrambled mapping).
# Each control maps to (allowed base method, extra env vars, training entrypoint).
CONTROLS = {
    "per-axis-ratio": ("ppo", {}, "experiments/per_axis_ratio/train.py"),
    "shared-ratio": ("divc-ppo", {"SHARED_RATIO": "1"}, "train_ur10e.py"),
    "scrambled": ("divc-ppo", {"AXIS_CREDIT_PERMUTATION": "cyclic"}, "train_ur10e.py"),
}

# Canonical paper runs in Table III-IV order: run name -> (method, control, training script).
RUN_SPECS = {
    "ppo": ("ppo", None, "train_ur10e.py"),
    "per-axis-ratio": ("ppo", "per-axis-ratio", "experiments/per_axis_ratio/train.py"),
    "shared-ratio": ("divc-ppo", "shared-ratio", "train_ur10e.py"),
    "divc-ppo": ("divc-ppo", None, "train_ur10e.py"),
    "scrambled": ("divc-ppo", "scrambled", "train_ur10e.py"),
}

NOMINAL_EVAL = {"EVAL_NUM_ENVS": "128", "EVAL_MIN_EPISODES": "1000"}
BATTERY_EVAL = {"EVAL_NUM_ENVS": "100", "EVAL_MIN_EPISODES": "100"}

# Deployment perturbations (Table V, Fig. 5); evaluated without retraining.
NOISE_STD = ("0.0001", "0.00025", "0.0005", "0.001", "0.0015", "0.0025")  # x 640 px = 0.064-1.6 px
RADII_M = ("0.06", "0.08", "0.10", "0.12", "0.14")
ACTION_SCALES_M = ("0.020", "0.025", "0.030", "0.035", "0.040")
CONDITIONS = {"nominal": {}}
CONDITIONS.update({f"noise_{s}": {"YOLO_OBS_NOISE_STD": s} for s in NOISE_STD})
CONDITIONS.update({f"ood_r{r}": {"PLAY_OBJECT_RADIUS_M": r} for r in RADII_M})
CONDITIONS.update({f"scale_{a}": {"POSITION_SCALE_M": a} for a in ACTION_SCALES_M})


def training_script(method: str, control: str | None = None) -> str:
    """Return the training entrypoint for the given method and mechanism control."""
    if control is None:
        return "train_ur10e.py"
    allowed, _, script = CONTROLS[control]
    if method != allowed:
        raise ValueError(f"Control {control!r} applies to {allowed!r}, not {method!r}")
    return script


def method_env(
    method: str,
    control: str | None = None,
    *,
    asymmetric_critic: bool = False,
    reward_source: str = "gt",
) -> dict[str, str]:
    if reward_source not in ("gt", "vision"):
        raise ValueError(f"Unsupported reward_source {reward_source!r}; expected 'gt' or 'vision'")
    sym_arm, asym_arm, per_axis = METHODS[method]
    if control is not None:
        allowed, extra, _ = CONTROLS[control]
        if method != allowed:
            raise ValueError(f"Control {control!r} applies to {allowed!r}, not {method!r}")
    else:
        extra = {}
    arm = asym_arm if asymmetric_critic else sym_arm
    flag = "1" if per_axis else "0"
    env = dict(
        COMMON_ENV,
        ABLATION10_ARM=str(arm),
        ASYMMETRIC_CRITIC="1" if asymmetric_critic else "0",
        REWARD_ERROR_SOURCE=reward_source,
        DECOMPOSED_ADVANTAGE=flag,
        SINGLE_DECOMPOSED_ADVANTAGE=flag,
    )
    env.update(extra)
    return env


def condition_env(condition: str) -> dict[str, str]:
    base = NOMINAL_EVAL if condition == "nominal" else BATTERY_EVAL
    return dict(base, ABLATION_EVAL_CONDITION=condition, **CONDITIONS[condition])


def _main(argv):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("method")
    m.add_argument("name", choices=tuple(METHODS))
    m.add_argument("--control", choices=tuple(CONTROLS))
    m.add_argument("--asymmetric-critic", action="store_true")
    m.add_argument("--reward-source", choices=("gt", "vision"), default="gt")
    c = sub.add_parser("condition")
    c.add_argument("name", choices=tuple(CONDITIONS))
    args = parser.parse_args(argv)
    env = (
        method_env(
            args.name,
            args.control,
            asymmetric_critic=args.asymmetric_critic,
            reward_source=args.reward_source,
        )
        if args.kind == "method"
        else condition_env(args.name)
    )
    for key, value in env.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
