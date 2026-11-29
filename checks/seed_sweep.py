"""Measure how often a seed's environment produces a history that's hard for the oracle to
reason about quickly. For each seed: generate the environment, drive it with random
interventions (no agent, no API calls), then check whether the oracle can confirm the TRUE
answer -- which must always be possible -- within a timeout, for a handful of Observational
and Counterfactual queries. Those two types are the ones that have repeatedly timed out in
real runs, regardless of model or exploration strategy; VariableIntervention and Affects
reliably resolve fast and aren't tested here."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np

from experiment import EnvConfig, Episode, generate_environment
from sample_queries import sample_observational, sample_counterfactual
from oracle import evalObservational, evalCounterfactual

NUM_SEEDS = 20
STEPS = 70
CHECKS_PER_TYPE = 4
TIMEOUT_MS = 30_000
EPS = 0.01

BASE_CONFIG = dict(n=5, k=100.0, p=0.5, edge_prob=0.4, max_parents=2, max_iv_parents=2, coef_range=3.0, drift=True)


def run_random_history(env, steps: int, rng: np.random.Generator) -> Episode:
    intervenable = [i for i in range(env.config.n) if env.intervenable[i]]
    episode = Episode(env, budget=steps)
    for _ in range(steps):
        interventions = {}
        for v in intervenable:
            if rng.random() < 0.7:
                interventions[v] = float(rng.uniform(-env.config.k, env.config.k))
        episode.act(interventions)
    return episode


def check_seed(seed: int) -> tuple[int, int]:
    """Returns (timeouts, total_checks_run)."""
    env = generate_environment(EnvConfig(seed=seed, **BASE_CONFIG))
    episode = run_random_history(env, STEPS, np.random.default_rng(seed))
    qrng = np.random.default_rng(seed + 10_000)

    timeouts = 0
    total = 0

    for _ in range(CHECKS_PER_TYPE):
        q, true = sample_observational(episode, qrng)
        result = evalObservational(episode, q, true, timeout_ms=TIMEOUT_MS, eps=EPS)
        total += 1
        if result is None:
            timeouts += 1
        elif result is False:
            print(f"  [seed {seed}] WARNING: true answer came back impossible for an Observational query", flush=True)

    found = 0
    tries = 0
    while found < CHECKS_PER_TYPE and tries < 4 * CHECKS_PER_TYPE:
        tries += 1
        cf = sample_counterfactual(episode, qrng)
        if cf is None:
            continue
        found += 1
        q, true = cf
        result = evalCounterfactual(episode, q, true, timeout_ms=TIMEOUT_MS, eps=EPS)
        total += 1
        if result is None:
            timeouts += 1
        elif result is False:
            print(f"  [seed {seed}] WARNING: true answer came back impossible for a Counterfactual query", flush=True)

    return timeouts, total


if __name__ == "__main__":
    results = []
    for seed in range(1, NUM_SEEDS + 1):
        start = time.time()
        timeouts, total = check_seed(seed)
        results.append((seed, timeouts, total))
        print(f"seed {seed}: {timeouts}/{total} checks timed out ({time.time() - start:.1f}s)", flush=True)

    print("\n=== summary ===", flush=True)
    for seed, timeouts, total in results:
        print(f"seed {seed}: {timeouts}/{total}", flush=True)

    counts: dict[int, int] = {}
    for _, timeouts, _total in results:
        counts[timeouts] = counts.get(timeouts, 0) + 1
    print(f"\ndistribution (timeouts out of {CHECKS_PER_TYPE * 2} -> number of seeds):", flush=True)
    for k in sorted(counts):
        print(f"  {k}/{CHECKS_PER_TYPE * 2}: {counts[k]} seed(s)", flush=True)
