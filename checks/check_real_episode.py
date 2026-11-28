"""Structural-rejection checks against a real (already-happened) episode, instead of a
synthetic one we construct ourselves. The core idea for VariableIntervention/Counterfactual/
Observational: reuse a transition that actually happened -- its outcome is already a hard
constraint from history, so the real recorded value must be accepted, and a different value
for that same transition must be rejected. For Affects: find a step where one intervenable
variable was set to something and every other intervenable variable's value was exactly 0
that step, and some other (non-forced) variable changed -- that isolates the one variable as
the only possible explanation, but only under drift=False (see note in check_affects)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np

from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery
from oracle import evalObservational, evalVariableIntervention, evalCounterfactual, evalAffects
from sample_queries import sample_observational


def sensitivity_variable_intervention(ep, num_samples: int = 20, timeout_ms: int = 30_000, seed: int = 0) -> None:
    """One fresh hypothetical query (not literally a recorded transition) against the real
    full history: force a random intervenable variable to a new random value from the
    current real state, sample candidate answers for another variable uniformly across
    [-k, k], and see what fraction the solver rejects."""
    rng = np.random.default_rng(seed)
    n, k = ep.env.config.n, ep.env.config.k
    iv_idx = [i for i in range(n) if ep.env.intervenable[i]]
    if not iv_idx:
        print("no intervenable variables; skipping", flush=True)
        return

    forced = {int(rng.choice(iv_idx)): float(rng.uniform(-k, k))}
    target = next(i for i in range(n) if i not in forced)
    q = VariableInterventionQuery(state=ep.state, interventions=tuple(forced.items()), target_variable=target)

    samples = rng.uniform(-k, k, num_samples)
    rejected = timeouts = 0
    t0 = time.time()
    for a in samples:
        r = evalVariableIntervention(ep, q, float(a), timeout_ms)
        if r is None:
            timeouts += 1
        elif not r:
            rejected += 1
    print(f"variable-intervention (real): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def sensitivity_observational(ep, num_samples: int = 20, timeout_ms: int = 30_000, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    k = ep.env.config.k
    q, _ = sample_observational(ep, rng)

    samples = rng.uniform(-k, k, num_samples)
    rejected = timeouts = 0
    t0 = time.time()
    for a in samples:
        r = evalObservational(ep, q, float(a), timeout_ms)
        if r is None:
            timeouts += 1
        elif not r:
            rejected += 1
    print(f"observational (real): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def sweep_eps_observational(ep, eps_values: list[float], num_samples: int = 20, timeout_ms: int = 30_000, seed: int = 1) -> None:
    """Same single sampled query and same sampled candidate answers across every eps value,
    same as the other sweep_eps_* functions."""
    rng = np.random.default_rng(seed)
    k = ep.env.config.k
    q, _ = sample_observational(ep, rng)
    samples = rng.uniform(-k, k, num_samples)

    for eps in eps_values:
        rejected = timeouts = 0
        t0 = time.time()
        for a in samples:
            r = evalObservational(ep, q, float(a), timeout_ms, eps)
            if r is None:
                timeouts += 1
            elif not r:
                rejected += 1
        print(f"  eps={eps} ({eps / k:.0%} of k): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def sensitivity_counterfactual(ep, num_samples: int = 20, timeout_ms: int = 30_000, depth: int = 1, seed: int = 2) -> None:
    rng = np.random.default_rng(seed)
    n, k = ep.env.config.n, ep.env.config.k
    iv_idx = [i for i in range(n) if ep.env.intervenable[i]]
    candidates = [t for t in range(len(ep.history)) if t + depth < len(ep.history)]
    if not iv_idx or not candidates:
        print("no intervenable variables or not enough history; skipping", flush=True)
        return

    step_ = int(rng.choice(candidates))
    final_forced = ep.history[step_ + depth][0]
    forced = {int(rng.choice(iv_idx)): float(rng.uniform(-k, k))}
    target = next(i for i in range(n) if i not in final_forced)
    q = CounterfactualQuery(step=step_, interventions=tuple(forced.items()), variable=target, step_depth=depth)

    samples = rng.uniform(-k, k, num_samples)
    rejected = timeouts = 0
    t0 = time.time()
    for a in samples:
        r = evalCounterfactual(ep, q, float(a), timeout_ms)
        if r is None:
            timeouts += 1
        elif not r:
            rejected += 1
    print(f"counterfactual (real, depth={depth}): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def sweep_eps_variable_intervention(ep, eps_values: list[float], num_samples: int = 20, timeout_ms: int = 30_000, seed: int = 0) -> None:
    """Same single sampled query and same sampled candidate answers across every eps value,
    so the comparison isolates the effect of eps alone, not a different random question
    each time."""
    rng = np.random.default_rng(seed)
    n, k = ep.env.config.n, ep.env.config.k
    iv_idx = [i for i in range(n) if ep.env.intervenable[i]]
    if not iv_idx:
        print("no intervenable variables; skipping", flush=True)
        return

    forced = {int(rng.choice(iv_idx)): float(rng.uniform(-k, k))}
    target = next(i for i in range(n) if i not in forced)
    q = VariableInterventionQuery(state=ep.state, interventions=tuple(forced.items()), target_variable=target)
    samples = rng.uniform(-k, k, num_samples)

    for eps in eps_values:
        rejected = timeouts = 0
        t0 = time.time()
        for a in samples:
            r = evalVariableIntervention(ep, q, float(a), timeout_ms, eps)
            if r is None:
                timeouts += 1
            elif not r:
                rejected += 1
        print(f"  eps={eps} ({eps / k:.0%} of k): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def sweep_eps_counterfactual(ep, eps_values: list[float], num_samples: int = 20, timeout_ms: int = 30_000, depth: int = 1, seed: int = 2) -> None:
    rng = np.random.default_rng(seed)
    n, k = ep.env.config.n, ep.env.config.k
    iv_idx = [i for i in range(n) if ep.env.intervenable[i]]
    candidates = [t for t in range(len(ep.history)) if t + depth < len(ep.history)]
    if not iv_idx or not candidates:
        print("no intervenable variables or not enough history; skipping", flush=True)
        return

    step_ = int(rng.choice(candidates))
    final_forced = ep.history[step_ + depth][0]
    forced = {int(rng.choice(iv_idx)): float(rng.uniform(-k, k))}
    target = next(i for i in range(n) if i not in final_forced)
    q = CounterfactualQuery(step=step_, interventions=tuple(forced.items()), variable=target, step_depth=depth)
    samples = rng.uniform(-k, k, num_samples)

    for eps in eps_values:
        rejected = timeouts = 0
        t0 = time.time()
        for a in samples:
            r = evalCounterfactual(ep, q, float(a), timeout_ms, eps)
            if r is None:
                timeouts += 1
            elif not r:
                rejected += 1
        print(f"  eps={eps} ({eps / k:.0%} of k): rejected {rejected}/{num_samples}, {timeouts} timed out ({time.time() - t0:.1f}s)", flush=True)


def check_variable_intervention(ep, num_checks: int = 10, timeout_ms: int = 30_000) -> None:
    n = ep.env.config.n
    candidates = []
    for t, (forced, _) in enumerate(ep.history):
        for i in range(n):
            if i not in forced:
                candidates.append((t, i))

    passes = timeouts = 0
    for t, target in candidates[:num_checks]:
        pre_state = ep.env.start if t == 0 else ep.history[t - 1][1]
        forced = ep.history[t][0]
        true_value = ep.history[t][1][target]
        q = VariableInterventionQuery(state=pre_state, interventions=tuple(forced.items()), target_variable=target)

        true_r = evalVariableIntervention(ep, q, true_value, timeout_ms)
        false_r = evalVariableIntervention(ep, q, true_value + 1.0, timeout_ms)

        if true_r is None or false_r is None:
            timeouts += 1
            print(f"  step={t} target={target}: TIMEOUT (true={true_r}, false={false_r})", flush=True)
        elif true_r and not false_r:
            passes += 1
        else:
            print(f"  step={t} target={target}: FAILED (true_accepted={true_r}, false_rejected={not false_r})", flush=True)

    print(f"variable-intervention (real): {passes}/{len(candidates[:num_checks])} passed, {timeouts} timed out", flush=True)


def check_observational(ep, num_checks: int = 10, timeout_ms: int = 30_000) -> None:
    n = ep.env.config.n
    ni_steps = [t for t, (forced, _) in enumerate(ep.history) if not forced]

    passes = timeouts = 0
    tested = 0
    for t in ni_steps[:num_checks]:
        result = ep.history[t][1]
        observed_idx, target = 0, 1 if n > 1 else 0
        if observed_idx == target:
            continue
        q = ObservationalQuery(observed=((observed_idx, result[observed_idx]),), target_variable=target)
        true_value = result[target]

        true_r = evalObservational(ep, q, true_value, timeout_ms)
        false_r = evalObservational(ep, q, true_value + 1.0, timeout_ms)

        tested += 1
        if true_r is None or false_r is None:
            timeouts += 1
            print(f"  step={t}: TIMEOUT (true={true_r}, false={false_r})", flush=True)
        elif true_r and not false_r:
            passes += 1
        else:
            print(f"  step={t}: result (true_accepted={true_r}, false_rejected={not false_r})", flush=True)

    print(f"observational (real): {passes}/{tested} passed cleanly, {timeouts} timed out, {len(ni_steps)} real NI steps available", flush=True)


def check_counterfactual(ep, num_checks: int = 10, depth: int = 1, timeout_ms: int = 30_000) -> None:
    n = ep.env.config.n
    candidates = [t for t in range(len(ep.history)) if t + depth < len(ep.history)]

    passes = timeouts = 0
    tested = 0
    for t in candidates[:num_checks]:
        final_forced = ep.history[t + depth][0]
        targets = [i for i in range(n) if i not in final_forced]
        if not targets:
            continue
        target = targets[0]
        real_action = ep.history[t][0]
        true_value = ep.history[t + depth][1][target]

        q = CounterfactualQuery(step=t, interventions=tuple(real_action.items()), variable=target, step_depth=depth)
        true_r = evalCounterfactual(ep, q, true_value, timeout_ms)
        false_r = evalCounterfactual(ep, q, true_value + 1.0, timeout_ms)

        tested += 1
        if true_r is None or false_r is None:
            timeouts += 1
            print(f"  step={t} depth={depth} target={target}: TIMEOUT (true={true_r}, false={false_r})", flush=True)
        elif true_r and not false_r:
            passes += 1
        else:
            print(f"  step={t} depth={depth} target={target}: FAILED (true_accepted={true_r}, false_rejected={not false_r})", flush=True)

    print(f"counterfactual (real, depth={depth}): {passes}/{tested} passed, {timeouts} timed out", flush=True)


def find_affects_evidence(ep) -> list[tuple[int, int, int]]:
    """(step, cause, effect) triples where cause was forced, every other intervenable
    variable's resulting value that step was exactly 0, and effect (not forced, not cause)
    changed from its previous value."""
    env = ep.env
    n = env.config.n
    iv_idx = [i for i in range(n) if env.intervenable[i]]
    found = []
    for t, (forced, result) in enumerate(ep.history):
        prev = env.start if t == 0 else ep.history[t - 1][1]
        for cause in forced:
            if cause not in iv_idx:
                continue
            if any(result[j] != 0 for j in iv_idx if j != cause):
                continue
            for effect in range(n):
                if effect == cause or effect in forced:
                    continue
                if result[effect] != prev[effect]:
                    found.append((t, cause, effect))
    return found


def check_affects(ep, num_checks: int = 10, timeout_ms: int = 30_000) -> None:
    drift = ep.env.config.drift
    evidence = find_affects_evidence(ep)
    print(f"found {len(evidence)} candidate (step, cause, effect) triples with isolated evidence", flush=True)

    if drift:
        print("drift=True: no guaranteed rejection is possible here (see check_real_episode.py docstring); "
              "only checking that each real 'yes' fact is accepted.", flush=True)

    passes = timeouts = 0
    for t, cause, effect in evidence[:num_checks]:
        yes_r = evalAffects(ep, AffectsQuery(cause, effect), True, timeout_ms)
        if yes_r is None:
            timeouts += 1
            print(f"  step={t} cause={cause} effect={effect}: TIMEOUT on yes-claim", flush=True)
            continue
        if not drift:
            no_r = evalAffects(ep, AffectsQuery(cause, effect), False, timeout_ms)
            if no_r is None:
                timeouts += 1
                print(f"  step={t} cause={cause} effect={effect}: TIMEOUT on no-claim", flush=True)
                continue
            if yes_r and not no_r:
                passes += 1
            else:
                print(f"  step={t} cause={cause} effect={effect}: FAILED (yes_accepted={yes_r}, no_rejected={not no_r})", flush=True)
        else:
            if yes_r:
                passes += 1
            else:
                print(f"  step={t} cause={cause} effect={effect}: FAILED (real yes-fact rejected)", flush=True)

    print(f"affects (real): {passes}/{len(evidence[:num_checks])} passed, {timeouts} timed out", flush=True)


if __name__ == "__main__":
    import sys
    from persist import load_episode

    path = sys.argv[1] if len(sys.argv) > 1 else "episodes/seed87_49steps.json"
    ep = load_episode(path)
    print(f"loaded {path}: n={ep.env.config.n}, drift={ep.env.config.drift}, steps={ep.steps_used}", flush=True)

    print("\n=== variable intervention ===", flush=True)
    check_variable_intervention(ep)
    print("\n=== observational ===", flush=True)
    check_observational(ep)
    print("\n=== counterfactual ===", flush=True)
    check_counterfactual(ep)
    print("\n=== affects ===", flush=True)
    check_affects(ep)
