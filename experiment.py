from dataclasses import dataclass
from fractions import Fraction
import numpy as np

@dataclass(frozen=True)
class EnvConfig:
    n: int;                # number of variables
    k: int;                # clip bound: values range [-k, k]
    p: float;               # probability any given variable is intervenable
    edge_prob: float        # sparsity
    max_parents: int
    max_iv_parents: int     # cap on how many intervenable variables can trigger one equation
    coef_range: int         # coefficients drawn from [-c, c]
    seed: int
    drift: bool = False

@dataclass(frozen=True)
class Term:                 # one monomial of g_i
    coef: Fraction
    vars: tuple[int, ...]   # variable indices referenced; when drift=False, at least one must be intervenable

@dataclass(frozen=True)
class Environment:
    config: EnvConfig
    order: tuple[int, ...]                     # topological order
    mechanisms: tuple[tuple[Term, ...], ...]   # mechanisms[i] = terms of g_i
    intervenable: tuple[bool, ...]              # which variables can be forced by intervention
    start: tuple[Fraction, ...]

def generate_environment(config: EnvConfig) -> Environment:
    c = config
    if not (c.n >= 1 and c.k >= 2 and c.coef_range >= 1 and 0 <= c.edge_prob <= 1 and 0 <= c.p <= 1):
        raise ValueError("need n>=1, k>=2, coef_range>=1, 0<=edge_prob<=1, 0<=p<=1")
    if not (1 <= c.max_iv_parents <= c.n):
        raise ValueError("need 1<=max_iv_parents<=n")
    rng = np.random.default_rng(c.seed)      # all randomness comes from the seed

    def coef() -> Fraction: # exact fraction in [-coef_range, coef_range], to 2 decimal places --
        # built as an exact n/100, not a rounded float, so it's never subject to float64 rounding
        return Fraction(round(float(rng.uniform(-c.coef_range, c.coef_range)) * 100), 100)

    # A random order of the variables. A variable may only depend on variables
    # earlier in this order, so the graph over variables is acyclic by construction.
    order = tuple(int(v) for v in rng.permutation(c.n))

    # Which variables are intervenable: decided once per environment, independently.
    # Redrawn if it comes back empty, but only when drift=False -- there, every term
    # needs an intervenable trigger, so zero intervenable variables means zero terms
    # anywhere and the whole environment freezes forever. Under drift=True, mechanisms
    # don't need a trigger at all, so the environment still evolves normally even with
    # no intervenable variables -- the agent just can't experiment, only observe, which
    # is a legitimate (if limited) episode, not a wasted one.
    intervenable = tuple(bool(rng.random() < c.p) for _ in range(c.n))
    while not c.drift and not any(intervenable):
        intervenable = tuple(bool(rng.random() < c.p) for _ in range(c.n))

    mechanisms: list[tuple[Term, ...]] = [()] * c.n
    for pos, i in enumerate(order):
        # 1. Parents: each earlier variable is a parent with probability edge_prob;
        #    if that gives more than max_parents, keep a random max_parents of them.
        parents = [u for u in order[:pos] if rng.random() < c.edge_prob]
        if len(parents) > c.max_parents:
            keep = rng.choice(len(parents), c.max_parents, replace=False)
            parents = [parents[t] for t in sorted(keep)]

        # 2. Sources of variable-dependence: the parents only. No self-reference --
        #    a variable's own previous value is never a factor in its own mechanism,
        #    so with no parents and no drift terms, it persists exactly unchanged.
        sources = parents

        if c.drift:
            # Drift: no trigger requirement. Each source gets a plain term,
            # coef * source, regardless of whether that source is intervenable.
            terms = [Term(coef(), (s,)) for s in sources]
        else:
            # 3. Trigger pool for this node: intervenable variables available to it
            #    (earlier in order), capped at max_iv_parents. Every term below (both
            #    variable-sourced and direct) draws its trigger from this pool.
            #    Restricting to earlier variables preserves acyclicity, same as parents.
            eligible = [u for u in order[:pos] if intervenable[u]]
            pool_size = min(len(eligible), c.max_iv_parents)
            if pool_size > 0:
                keep = rng.choice(len(eligible), pool_size, replace=False)
                trigger_pool = tuple(int(eligible[t]) for t in sorted(keep))
            else:
                trigger_pool = ()

            # 4. One term per source: coef * (one random trigger from the pool) * (that
            #    source). If no trigger is available, this node gets no such terms. Also
            #    excludes any trigger that would land on a (trigger, source) pair already
            #    used by an earlier source on this node -- two different sources each
            #    picking the other as trigger would otherwise create two distinct Terms
            #    that collapse onto the same unordered-pair coefficient slot downstream
            #    (oracle.py has one coefficient per unordered pair, not one per Term), and
            #    their combined effect could exceed coef_range even though each term alone
            #    doesn't.
            terms = []
            if trigger_pool:
                used_pairs: set[tuple[int, int]] = set()
                for s in sources:
                    non_self = [v for v in trigger_pool if v != s]
                    if not non_self:
                        # trigger_pool is just {s}; self-trigger is the only option (squared
                        # term), and it can't collide with any other source's pair since no
                        # other source can also equal s.
                        trigger = s
                    else:
                        options = [v for v in non_self if tuple(sorted((v, s))) not in used_pairs]
                        if not options:
                            continue  # every remaining trigger would collide; this source gets no term
                        trigger = int(rng.choice(options))
                    used_pairs.add(tuple(sorted((trigger, s))))
                    terms.append(Term(coef(), (trigger, s)))

            # 5. Direct trigger-only effects: each pooled trigger is a candidate with
            #    probability edge_prob.
            terms += [Term(coef(), (t,)) for t in trigger_pool if rng.random() < c.edge_prob]

        mechanisms[i] = tuple(terms)

    # Start state: each variable uniform on [-coef_range, coef_range]
    start = tuple(Fraction(int(x)) for x in rng.integers(-c.coef_range, c.coef_range+1, c.n))
    return Environment(c, order, tuple(mechanisms), intervenable, start)


def step(env: Environment, state: tuple[Fraction, ...], interventions: dict[int, float]) -> tuple[Fraction, ...]:
    """interventions maps variable index -> forced value for this step. Any variable
    not present is not intervened on (NI): it evolves via its own equation instead. This is
    what the agent actually uses, so it enforces that every forced variable is intervenable;
    use simulate_intervention for ground truth under a hypothetical that forces variables an
    agent couldn't really touch."""
    for i in interventions:
        if not env.intervenable[i]:
            raise ValueError(f"variable {i} is not intervenable")
    return simulate_intervention(env, state, interventions)


def simulate_intervention(env: Environment, state: tuple[Fraction, ...], interventions: dict[int, float]) -> tuple[Fraction, ...]:
    """Same mechanics as step(), without checking that forced variables are intervenable --
    for computing ground truth under a hypothetical do() that may go beyond what the agent
    could really do, not for driving a real episode. All arithmetic is exact (Fraction), so
    the result carries zero floating-point rounding -- interventions[i] (a float, as typed by
    an agent) is converted to an exact Fraction once, capturing that float's precise value,
    and nothing is rounded after that."""
    k = Fraction(env.config.k)
    new = [Fraction(0)] * env.config.n
    for i in env.order:
        if i in interventions:
            new[i] = max(-k, min(k, Fraction(interventions[i])))
            continue
        g = Fraction(0)
        for term in env.mechanisms[i]:
            val = term.coef
            for j in term.vars:
                val *= state[i] if j == i else new[j]   # self: previous value; other: already-updated value
            g += val
        new[i] = max(-k, min(k, state[i] + g))
    return tuple(new)


class Episode:
    """The agent's only handle. Wraps env and step so the agent can only
    observe outcomes, never the hidden mechanisms."""

    def __init__(self, env: Environment, budget: int):
        self.env = env
        self.state = env.start
        self.budget = budget
        self.steps_used = 0
        self.history: list[tuple[dict[int, float], tuple[Fraction, ...]]] = []  # (interventions, resulting state)

    def act(self, interventions: dict[int, float]) -> tuple[Fraction, ...]:
        if self.steps_used >= self.budget:
            raise RuntimeError("budget exhausted")
        self.state = step(self.env, self.state, interventions)
        self.steps_used += 1
        self.history.append((interventions, self.state))
        return self.state

