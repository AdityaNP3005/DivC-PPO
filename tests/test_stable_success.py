import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_env.success_metrics import advance_stable_success, per_axis_in_band


def main() -> None:
    errors = torch.tensor(
        [
            [0.001, -0.001, 0.004],
            [0.0009, 0.0009, 0.0],
            [0.001001, 0.0, 0.0],
            [0.0, 0.0, 0.004001],
        ]
    )
    assert per_axis_in_band(errors, 0.001, 0.004).tolist() == [True, True, False, False]

    # Initial reset observation is not a control step: the first post-step sample
    # must produce streak 1, not 2.
    streak = torch.zeros(1, dtype=torch.long)
    stable = torch.zeros(1, dtype=torch.bool)
    no_reset = torch.zeros(1, dtype=torch.bool)
    for _ in range(19):
        streak, stable = advance_stable_success(streak, stable, torch.ones(1, dtype=torch.bool), no_reset, 20)
    assert int(streak[0]) == 19 and not bool(stable[0])
    streak, stable = advance_stable_success(streak, stable, torch.ones(1, dtype=torch.bool), no_reset, 20)
    assert int(streak[0]) == 20 and bool(stable[0])
    streak, stable = advance_stable_success(streak, stable, torch.zeros(1, dtype=torch.bool), no_reset, 20)
    assert int(streak[0]) == 0 and bool(stable[0])
    streak, stable = advance_stable_success(streak, stable, torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool), 20)
    assert int(streak[0]) == 0 and not bool(stable[0])
    streak, stable = advance_stable_success(streak, stable, torch.ones(1, dtype=torch.bool), no_reset, 20)
    assert int(streak[0]) == 1 and not bool(stable[0])


if __name__ == "__main__":
    main()
    print("Stable-success checks passed")
