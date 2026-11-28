"""Sanity checks for oracle.py: verify it genuinely rejects answers that are actually
impossible (not just answers that happen to be far from one known true value), and
measure how tightly a real observed history constrains the hypothesis space. One pair of
checks (structural rejection + sensitivity analysis) per query type, except AffectsQuery,
whose answer is boolean rather than a sampled number, so only structural rejection applies."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

import numpy as np

from experiment import EnvConfig, generate_environment, Episode, step
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery
from oracle import evalObservational, evalVariableIntervention, evalCounterfactual, evalAffects


# ---------------------------------------------------------------------------
# VariableInterventionQuery
# ---------------------------------------------------------------------------

def check_structural_rejection_variable_intervention(num_envs: int = 20) -> None:
    """Under drift=False, every term needs >=1 intervenable variable, so forcing every
    intervenable variable to 0 makes every term vanish regardless of the unknown
    coefficients -- every variable must stay exactly at its previous value. This holds
    even with zero observed history, since it's a property of the configured family, not
    of any specific data. Verify the solver actually enforces it on a held-out
    (non-intervenable) target."""
    passes = 0
    tested = 0
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.5, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=False)
        env = generate_environment(c)
        iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]
        non_iv_idx = [i for i in range(env.config.n) if i not in iv_idx]
        if not non_iv_idx:
            continue  # every variable intervenable; no held-out target for this check

        ep = Episode(env, budget=1)  # no history recorded at all
        forced = {i: 0.0 for i in iv_idx}
        target = non_iv_idx[0]
        true_value = env.start[target]

        q = VariableInterventionQuery(state=env.start, interventions=tuple(forced.items()), target_variable=target)
        true_accepted = evalVariableIntervention(ep, q, true_value)
        false_rejected = not evalVariableIntervention(ep, q, true_value + 1.0)

        tested += 1
        if true_accepted and false_rejected:
            passes += 1
        else:
            print(f"  seed {seed}: FAILED (true_accepted={true_accepted}, false_rejected={false_rejected})", flush=True)

    skipped = num_envs - tested
    print(f"variable-intervention structural rejection check: {passes}/{tested} passed ({skipped} skipped, all variables intervenable)", flush=True)


def sensitivity_analysis_variable_intervention(num_envs: int = 10, num_samples: int = 100, history_steps: int = 4) -> None:
    """For each environment: play a short real history, then pose one new hypothetical
    VariableInterventionQuery that doesn't literally repeat any already-observed
    transition. Sample candidate answers uniformly across [-k, k] and record what
    fraction the oracle rejects as impossible given the history. A low rejection rate
    means the history leaves the hypothesis space very loose."""
    rng = np.random.default_rng(0)
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.5, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=bool(rng.random() < 0.5))
        env = generate_environment(c)
        iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]
        if not iv_idx:
            print(f"  seed {seed}: skipped, no intervenable variables", flush=True)
            continue

        ep = Episode(env, budget=history_steps)
        for _ in range(history_steps):
            forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
            ep.act(forced)

        state = ep.state
        forced_vars = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
        target = next(i for i in range(env.config.n) if i not in forced_vars)
        q = VariableInterventionQuery(state=state, interventions=tuple(forced_vars.items()), target_variable=target)

        samples = rng.uniform(-env.config.k, env.config.k, num_samples)
        rejected = sum(not evalVariableIntervention(ep, q, float(a)) for a in samples)

        print(f"  seed {seed} (drift={c.drift}): rejected {rejected}/{num_samples} sampled answers", flush=True)


# ---------------------------------------------------------------------------
# ObservationalQuery
# ---------------------------------------------------------------------------

def check_structural_rejection_observational(num_envs: int = 20) -> None:
    """ObservationalQuery no longer takes a state, so there's no parameter-free "everything
    stays put" guarantee to lean on here. Instead: generate a real (observed, target) pair
    by actually stepping the true environment with no intervention from a fresh random
    previous state -- that real pair must always be accepted. A target value outside
    [-k, k] is impossible regardless of coefficients, so it must always be rejected."""
    rng = np.random.default_rng(3)
    passes = 0
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.5, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=True)
        env = generate_environment(c)
        iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]

        ep = Episode(env, budget=4)
        for _ in range(4):
            forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))} if iv_idx else {}
            ep.act(forced)

        random_prev = tuple(float(rng.uniform(-env.config.k, env.config.k)) for _ in range(env.config.n))
        real_next = step(env, random_prev, {})

        observed_idx, target = 0, 1
        q = ObservationalQuery(observed=((observed_idx, real_next[observed_idx]),), target_variable=target)

        true_accepted = evalObservational(ep, q, real_next[target])
        false_rejected = not evalObservational(ep, q, env.config.k + 100.0)

        if true_accepted and false_rejected:
            passes += 1
        else:
            print(f"  seed {seed}: FAILED (true_accepted={true_accepted}, false_rejected={false_rejected})", flush=True)

    print(f"observational structural rejection check: {passes}/{num_envs} passed", flush=True)


def sensitivity_analysis_observational(num_envs: int = 10, num_samples: int = 100, history_steps: int = 4, max_observed: int = 2) -> None:
    """Same idea as the variable-intervention sensitivity analysis, but the query never
    forces or gives a state -- it just names a random subset of variables' resulting
    values and asks about one more."""
    rng = np.random.default_rng(1)
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.5, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=bool(rng.random() < 0.5))
        env = generate_environment(c)
        n = env.config.n
        iv_idx = [i for i in range(n) if env.intervenable[i]]
        if not iv_idx:
            print(f"  seed {seed}: skipped, no intervenable variables", flush=True)
            continue

        ep = Episode(env, budget=history_steps)
        for _ in range(history_steps):
            forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
            ep.act(forced)

        num_observed = int(rng.integers(1, min(max_observed, n - 1) + 1))
        observed_idx = [int(i) for i in rng.choice(n, num_observed, replace=False)]
        target = next(i for i in range(n) if i not in observed_idx)
        observed = tuple((i, float(rng.uniform(-env.config.k, env.config.k))) for i in observed_idx)
        q = ObservationalQuery(observed=observed, target_variable=target)

        samples = rng.uniform(-env.config.k, env.config.k, num_samples)
        rejected = sum(not evalObservational(ep, q, float(a)) for a in samples)

        print(f"  seed {seed} (drift={c.drift}): rejected {rejected}/{num_samples} sampled answers", flush=True)


# ---------------------------------------------------------------------------
# CounterfactualQuery
# ---------------------------------------------------------------------------

def check_structural_rejection_counterfactual(num_envs: int = 20, depth: int = 1) -> None:
    """The all-terms-vanish guarantee only holds across the whole counterfactual replay if
    every real action involved -- not just the hypothetical one -- also zeros every
    intervenable variable, since later steps reuse the real actions actually taken. So the
    test episode is built that way deliberately, rather than using any random history."""
    passes = 0
    tested = 0
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.5, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=False)
        env = generate_environment(c)
        iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]
        non_iv_idx = [i for i in range(env.config.n) if i not in iv_idx]
        if not non_iv_idx:
            continue

        zero_action = {i: 0.0 for i in iv_idx}
        ep = Episode(env, budget=depth + 2)
        for _ in range(depth + 2):
            ep.act(zero_action)  # every real action also zeros every intervenable variable

        step_ = 1
        target = non_iv_idx[0]
        pre_state = ep.history[step_ - 1][1]
        true_value = pre_state[target]  # must stay exactly the same forever

        q = CounterfactualQuery(step=step_, interventions=tuple(zero_action.items()), variable=target, step_depth=depth)
        true_accepted = evalCounterfactual(ep, q, true_value)
        false_rejected = not evalCounterfactual(ep, q, true_value + 1.0)

        tested += 1
        if true_accepted and false_rejected:
            passes += 1
        else:
            print(f"  seed {seed}: FAILED (true_accepted={true_accepted}, false_rejected={false_rejected})", flush=True)

    skipped = num_envs - tested
    print(f"counterfactual structural rejection check (depth={depth}): {passes}/{tested} passed ({skipped} skipped, all variables intervenable)", flush=True)


def sensitivity_analysis_counterfactual(num_envs: int = 5, num_samples: int = 20, history_steps: int = 5, depth: int = 1) -> None:
    """Deliberately modest sample/env/depth sizes: evalCounterfactual's solve time varies
    wildly between similar-sized instances (we measured anywhere from under a second to
    several minutes), so this keeps worst-case wall time bounded rather than chasing a
    large sample count."""
    rng = np.random.default_rng(2)
    for seed in range(num_envs):
        c = EnvConfig(n=4, k=10, p=0.6, edge_prob=0.6, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=bool(rng.random() < 0.5))
        env = generate_environment(c)
        iv_idx = [i for i in range(env.config.n) if env.intervenable[i]]
        if not iv_idx:
            print(f"  seed {seed}: skipped, no intervenable variables", flush=True)
            continue

        ep = Episode(env, budget=history_steps)
        for _ in range(history_steps):
            forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
            ep.act(forced)

        step_ = 1
        if step_ + depth >= len(ep.history):
            print(f"  seed {seed}: skipped, history too short for depth={depth}", flush=True)
            continue

        cf_forced = {int(rng.choice(iv_idx)): float(rng.uniform(-env.config.k, env.config.k))}
        target = next(i for i in range(env.config.n) if i not in cf_forced)
        q = CounterfactualQuery(step=step_, interventions=tuple(cf_forced.items()), variable=target, step_depth=depth)

        samples = rng.uniform(-env.config.k, env.config.k, num_samples)
        t0 = time.time()
        rejected = sum(not evalCounterfactual(ep, q, float(a)) for a in samples)

        print(f"  seed {seed} (drift={c.drift}): rejected {rejected}/{num_samples} sampled answers ({time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# AffectsQuery -- boolean answer, so only structural rejection applies, no
# sampled-answer sensitivity analysis.
# ---------------------------------------------------------------------------

def check_structural_rejection_affects(num_envs: int = 20) -> None:
    """With p=0 (no intervenable variables at all) and drift=False, every term everywhere
    is forced to zero -- so for every cause/effect pair, 'yes, cause affects effect' must
    be impossible, and 'no' must be the only possibility. Parameter-free, needs no history."""
    passes = 0
    for seed in range(num_envs):
        c = EnvConfig(n=5, k=10, p=0.0, edge_prob=0.5, max_parents=2, max_iv_parents=2,
                      coef_range=2, seed=seed, drift=False)
        env = generate_environment(c)
        ep = Episode(env, budget=1)

        ok = True
        for cause in range(env.config.n):
            for effect in range(env.config.n):
                if cause == effect:
                    continue
                yes_possible = evalAffects(ep, AffectsQuery(cause, effect), True)
                no_possible = evalAffects(ep, AffectsQuery(cause, effect), False)
                if yes_possible or not no_possible:
                    ok = False
                    print(f"  seed {seed}: FAILED on ({cause}->{effect}): yes_possible={yes_possible}, no_possible={no_possible}", flush=True)

        if ok:
            passes += 1

    print(f"affects structural rejection check: {passes}/{num_envs} passed", flush=True)


if __name__ == "__main__":
    print("=== variable-intervention ===", flush=True)
    check_structural_rejection_variable_intervention()
    # sensitivity_analysis_variable_intervention()
    print(flush=True)
    print("=== observational ===", flush=True)
    check_structural_rejection_observational()
    # sensitivity_analysis_observational()
    print(flush=True)
    print("=== counterfactual ===", flush=True)
    check_structural_rejection_counterfactual()
    # sensitivity_analysis_counterfactual()
    print(flush=True)
    print("=== affects ===", flush=True)
    check_structural_rejection_affects()
