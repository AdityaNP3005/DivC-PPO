"""Scrambled-mapping control check (Table IV): AXIS_CREDIT_PERMUTATION must swap the reward streams.

Checks decompose_step_reward directly so a silent no-op permutation cannot pass unnoticed.

Run: python3 tests/test_axis_credit_permutation.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TERMS = (
    "penalty_x", "abs_x", "exp_x_coarse", "exp_x", "gt_idle_x", "action_rate_x",
    "penalty_y", "abs_y", "exp_y_coarse", "exp_y", "gt_idle_y", "action_rate_y",
    "penalty_z", "abs_z", "exp_z_coarse", "exp_z", "gt_idle_z", "action_rate_z",
    "success_once", "stay_xy", "alive_penalty", "no_detection_penalty",
    "joint_limit_clamp",
)


def _streams(perm: str | None):
    for mod in [m for m in list(sys.modules) if "axis_rewards" in m or "config.policy" in m]:
        del sys.modules[mod]
    if perm is None:
        os.environ.pop("AXIS_CREDIT_PERMUTATION", None)
    else:
        os.environ["AXIS_CREDIT_PERMUTATION"] = perm
    from rl_env.policy.axis_rewards import AXIS_REWARD_TERMS, decompose_step_reward

    weight = {}
    for group, w in zip(AXIS_REWARD_TERMS, (1.0, 10.0, 100.0)):
        for name in group:
            weight[name] = w
    row = [weight.get(name, 0.0) for name in TERMS]
    step = torch.tensor([row], dtype=torch.float32)
    totals = [sum(w for n, w in weight.items() if w == g and n in TERMS) for g in (1.0, 10.0, 100.0)]
    return decompose_step_reward(TERMS, step)[0].tolist(), totals


def main() -> None:
    base, (gx, gy, gz) = _streams(None)
    assert base == [gx, gy, gz], f"identity mapping changed: {base} != {[gx, gy, gz]}"

    cyc, _ = _streams("cyclic")
    assert cyc == [gy, gz, gx], f"cyclic did not rotate the streams: {cyc}"

    rev, _ = _streams("reverse")
    assert rev == [gz, gy, gx], f"reverse did not mirror the streams: {rev}"

    _streams(None)
    print(f"identity {base} | cyclic {cyc} | reverse {rev} -> test_axis_credit_permutation OK")


if __name__ == "__main__":
    main()
