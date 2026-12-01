"""Sample benchmark questions for a finished episode, one function per query type. Each
sample_* function returns (query, true_answer), with true_answer computed directly from
the real environment (we have it, since we generated it). AffectsQuery isn't sampled --
with only n*(n-1) possible pairs, we enumerate all of them instead (see
all_affects_queries)."""
from fractions import Fraction

import numpy as np

from experiment import Environment, Episode, simulate_intervention
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery, graph_distance

# How many times more likely an intervenable variable is drawn than a non-intervenable one,
# when biasing a draw toward intervenable variables (used for forced/intervened variables,
# not for Observational's merely-observed ones).
IV_WEIGHT = 4.0

# How many times to redraw (forced variables, target) before giving up on finding a pair
# where at least one forced variable has a real causal path to the target -- otherwise the
# forced values can't possibly change the target's answer, making the question free/trivial.
_MAX_RESAMPLE_ATTEMPTS = 50


def _iv_biased_subset(n: int, intervenable: tuple[bool, ...], count: int, rng: np.random.Generator,
                       exclude: set[int] = frozenset()) -> list[int]:
    pool = [i for i in range(n) if i not in exclude]
    if not pool:
        return []
    count = min(count, len(pool))
    weights = np.array([IV_WEIGHT if intervenable[i] else 1.0 for i in pool], dtype=float)
    weights /= weights.sum()
    chosen = rng.choice(pool, size=count, replace=False, p=weights)
    return [int(i) for i in chosen]


def _uniform_subset(n: int, count: int, rng: np.random.Generator, exclude: set[int] = frozenset()) -> list[int]:
    pool = [i for i in range(n) if i not in exclude]
    count = min(count, len(pool))
    return [int(i) for i in rng.choice(pool, size=count, replace=False)]


def _never_changed(ep: Episode) -> set[int]:
    """Indices that are exactly constant across env.start and every real history state --
    forcing one of these to a different value is unconstrained by any real evidence, since
    its true coefficient was never isolated from the one value it was always multiplied by."""
    n = ep.env.config.n
    all_states = [ep.env.start] + [s for _, s in ep.history]
    return {i for i in range(n) if len({s[i] for s in all_states}) == 1}


def _decaying_count(max_count: int, rng: np.random.Generator, decay: float = 0.5) -> int:
    """How many variables to touch: mostly 1, geometrically less likely for each additional
    one, up to max_count."""
    weights = np.array([decay ** k for k in range(max_count)])
    weights /= weights.sum()
    return 1 + int(rng.choice(max_count, p=weights))


def sample_observational(ep: Episode, rng: np.random.Generator) -> tuple[ObservationalQuery, float]:
    env = ep.env
    n, k = env.config.n, env.config.k

    target = int(rng.integers(n))  # variable whose value we will try to predict, not observed
    # count = int(rng.integers(1, n))  # number of variables to observe, uniform over 1..n-1
    count = n-1 # observing all other variables is the only way to get a fully-determined observational query
    observed_idx = _uniform_subset(n, count, rng, exclude={target})  # indices of variables we observe, plain uniform

    # Previous state: half the time a real point from the episode's own trajectory, half the
    # time a freshly drawn synthetic point -- lets later analysis check whether grounding it
    # in real history changes anything. Fraction-wrapped so simulate_intervention's arithmetic
    # stays exact throughout -- mixing Fraction coefficients with a plain float state would
    # silently fall back to float arithmetic partway through.
    if rng.random() < 0.5:
        states = [env.start] + [s for _, s in ep.history]
        random_prev = states[int(rng.integers(len(states)))]
        source = "real"
    else:
        random_prev = tuple(Fraction(rng.uniform(-k, k)) for _ in range(n))
        source = "synthetic"
    real_next = simulate_intervention(env, random_prev, {})

    # Exact (numerator, denominator) pairs, not lossy floats -- same reasoning as
    # target_previous below: the oracle enforces these with strict equality, and a
    # float64-rounded value can make even the true answer look inconsistent once the
    # history has pinned the coefficients to a single exact model with no slack left.
    observed = tuple((i, (real_next[i].numerator, real_next[i].denominator)) for i in observed_idx)
    target_prev_frac = random_prev[target]
    query = ObservationalQuery(
        observed=observed, target_variable=target,
        target_previous=(target_prev_frac.numerator, target_prev_frac.denominator), source=source,
    )
    return query, float(real_next[target])


def sample_variable_intervention(ep: Episode, rng: np.random.Generator) -> tuple[VariableInterventionQuery, float] | None:
    """Returns None if no (forced variables, target) draw found a real causal path within
    the resample budget -- happens when every candidate target has no causal ancestors at
    all, so no intervention could ever change it."""
    env = ep.env
    n, k = env.config.n, env.config.k
    never_changed = _never_changed(ep)  # excluded from forced_idx -- see _never_changed's docstring

    for _ in range(_MAX_RESAMPLE_ATTEMPTS):
        count = _decaying_count(n-1, rng) # number of variables to intervene on, weighted toward 1
        forced_idx = _iv_biased_subset(n, env.intervenable, count, rng, exclude=never_changed) # indices of variables to intervene on, biased toward intervenable ones
        target = _uniform_subset(n, 1, rng, exclude=set(forced_idx))[0] # variable whose value we will try to predict, not intervened on
        if any(graph_distance(env, i, target) is not None for i in forced_idx):
            break
    else:
        return None

    forced = {i: float(rng.uniform(-k, k)) for i in forced_idx} # select values that we will force those variables to

    # context state: a random point along the real trajectory
    states = [env.start] + [s for _, s in ep.history]
    state = states[int(rng.integers(len(states)))]

    true_next = simulate_intervention(env, state, forced)
    query = VariableInterventionQuery(
        state=tuple(float(v) for v in state), interventions=tuple(forced.items()), target_variable=target,
    )
    return query, float(true_next[target])


def sample_counterfactual(ep: Episode, rng: np.random.Generator) -> tuple[CounterfactualQuery, float] | None:
    """Returns None if the episode's history isn't long enough for any valid (step, depth),
    or if no (forced variables, target) draw found a real causal path within the resample
    budget -- happens when every candidate target has no causal ancestors at all, so no
    intervention could ever change it."""
    env = ep.env
    n, k = env.config.n, env.config.k
    depth = int(rng.choice([1, 2]))  # how many steps after `step` the question is asked about

    valid_steps = [t for t in range(len(ep.history)) if t + depth < len(ep.history)]
    if not valid_steps:
        return None
    step_ = int(rng.choice(valid_steps))  # which real step's action is hypothetically changed

    final_forced = ep.history[step_ + depth][0]
    remaining = [i for i in range(n) if i not in final_forced]
    if not remaining:
        return None  # the real action at the final step forced every variable -- no valid target

    never_changed = _never_changed(ep)  # excluded from forced_idx -- see _never_changed's docstring
    real_forced_at_step = ep.history[step_][0]  # kept at their real values for anything not named below

    for _ in range(_MAX_RESAMPLE_ATTEMPTS):
        count = _decaying_count(n-1, rng)  # number of variables to intervene on instead, weighted toward 1
        forced_idx = _iv_biased_subset(n, env.intervenable, count, rng, exclude=never_changed)  # indices of variables to intervene on, biased toward intervenable ones
        target = int(rng.choice(remaining))  # variable whose value we will try to predict, not forced at the final step
        merged_size = len(set(real_forced_at_step) | set(forced_idx))
        if merged_size > n - 1:
            continue  # merging with the real step's own forced variables would force everything
        if any(graph_distance(env, i, target) is not None for i in forced_idx):
            break
    else:
        return None

    forced = {i: float(rng.uniform(-k, k)) for i in forced_idx}  # select values we will force those variables to instead

    pre_state = env.start if step_ == 0 else ep.history[step_ - 1][1]
    prev = pre_state
    for d in range(depth + 1):
        # At the hypothetically-changed step, merge rather than replace: only the named
        # variables change, any other variable really forced at that step keeps its real
        # value instead of silently reverting to evolving on its own.
        action = {**real_forced_at_step, **forced} if d == 0 else ep.history[step_ + d][0]
        prev = simulate_intervention(env, prev, action)
    true_value = float(prev[target])

    query = CounterfactualQuery(step=step_, interventions=tuple(forced.items()), variable=target, step_depth=depth)
    return query, true_value


def all_affects_queries(env: Environment) -> list[tuple[AffectsQuery, bool]]:
    """Every ordered (cause, effect) pair, with the real ground-truth answer: does cause
    actually appear, with a nonzero coefficient, in effect's real mechanism? Not sampled --
    with only n*(n-1) pairs, exhaustive is cheap and simple."""
    n = env.config.n
    out = []
    for cause in range(n):
        for effect in range(n):
            if cause == effect:
                continue
            truth = any(cause in t.vars for t in env.mechanisms[effect])
            out.append((AffectsQuery(cause, effect), truth))
    return out
