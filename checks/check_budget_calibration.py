"""Calibration experiment: does a longer random-intervention history reduce
underdeterminedness? One synthetic environment, one continuous random single-variable-
intervention trajectory, then the same eps-rejection test run on increasing prefixes of
that same trajectory (10, 20, 30, 40, 50 steps) -- so step count is the only thing that
changes between tests, not a fresh random draw each time."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from experiment import EnvConfig, generate_environment, Episode
from check_real_episode import sweep_eps_variable_intervention, sweep_eps_counterfactual

STEP_COUNTS = [10, 20, 30, 40, 50]
EPS_VALUES = [0.0, 0.005, 0.01, 0.05, 0.1, 0.25]
MAX_STEPS = max(STEP_COUNTS)


def truncate_episode(ep: Episode, n: int) -> Episode:
    """A new Episode holding only the first n steps of ep's history, same env."""
    truncated = Episode(ep.env, budget=n)
    truncated.history = ep.history[:n]
    truncated.steps_used = n
    truncated.state = ep.history[n - 1][1] if n > 0 else ep.env.start
    return truncated


c = EnvConfig(n=5, k=10.0, p=0.5, edge_prob=0.4, max_parents=2, max_iv_parents=2,
              coef_range=2.0, seed=87, drift=True)
env = generate_environment(c)
iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]
print("intervenable:", env.intervenable, flush=True)

rng = np.random.default_rng(0)
ep = Episode(env, budget=MAX_STEPS)
for _ in range(MAX_STEPS):
    forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
    ep.act(forced)
print(f"built one {MAX_STEPS}-step random-intervention trajectory", flush=True)

for n in STEP_COUNTS:
    print(f"\n=== {n} steps ===", flush=True)
    sub_ep = truncate_episode(ep, n)
    print("-- variable intervention --", flush=True)
    sweep_eps_variable_intervention(sub_ep, EPS_VALUES, num_samples=20, timeout_ms=30_000)
    print("-- counterfactual --", flush=True)
    sweep_eps_counterfactual(sub_ep, EPS_VALUES, num_samples=20, timeout_ms=30_000)
