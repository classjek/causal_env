from dataclasses import dataclass, replace
from itertools import product
import numpy as np

@dataclass(frozen=True)
class EnvConfig:
    n: int;                # number of variables (excluding lever variables)
    k: int;                # number of values each variable can take
    q: int;                # number of levers (lever variables)
    edge_prob: float        # sparsity
    max_parents: int
    max_lever_parents: int  # cap on how many levers directly affect one variable
    coef_range: int         # coefficients drawn from [-c, c]
    seed: int
    drift: bool = False

@dataclass(frozen=True)
class Term:                 # one monomial of g_i
    coef: float
    levers: tuple[int, ...]
    vars: tuple[int, ...]

@dataclass(frozen=True)
class Environment:
    config: EnvConfig
    order: tuple[int, ...]                     # topological order
    mechanisms: tuple[tuple[Term, ...], ...]   # mechanisms[i] = terms of g_i
    start: tuple[int, ...]

def generate_environment(config: EnvConfig) -> Environment:
    c = config
    if c.drift:
        raise NotImplementedError("drift is not supported yet")
    if not (c.n >= 1 and c.k >= 2 and c.q >= 2 and c.coef_range >= 1 and 0 <= c.edge_prob <= 1):
        raise ValueError("need n>=1, k>=2, q>=2, coef_range>=1, 0<=edge_prob<=1")
    if not (1 <= c.max_lever_parents <= c.q):
        raise ValueError("need 1<=max_lever_parents<=q")
    rng = np.random.default_rng(c.seed)      # all randomness comes from the seed
 
    def coef() -> float: # real number in [-coef_range, coef_range], rounded to 2 decimal places
        return round(float(rng.uniform(-c.coef_range, c.coef_range)), 2)
 
    # A random order of the variables. A variable may only depend on variables
    # earlier in this order, so the graph over variables is acyclic by construction.
    order = tuple(int(v) for v in rng.permutation(c.n))

    mechanisms: list[tuple[Term, ...]] = [()] * c.n
    for pos, i in enumerate(order):
        # 1. Parents: each earlier variable is a parent with probability edge_prob;
        #    if that gives more than max_parents, keep a random max_parents of them.
        parents = [u for u in order[:pos] if rng.random() < c.edge_prob]
        if len(parents) > c.max_parents:
            keep = rng.choice(len(parents), c.max_parents, replace=False)
            parents = [parents[t] for t in sorted(keep)]

        # 2. Levers available to this node: a random subset of size at most
        #    max_lever_parents. Every term below (both variable-sourced and
        #    direct) draws its lever from this pool, so max_lever_parents bounds
        #    the total number of distinct levers feeding the node, not just the
        #    direct-effect terms.
        pool_size = min(c.q, c.max_lever_parents)
        lever_pool = tuple(int(a) for a in rng.choice(c.q, pool_size, replace=False))

        # 3. Sources of variable-dependence: the parents, plus (with probability
        #    edge_prob) variable i's own previous value, written as index i.
        sources = parents + ([i] if rng.random() < c.edge_prob else [])

        # 4. One term per source: coef * (one random lever from the pool) * (that source).
        terms = [Term(coef(), (int(rng.choice(lever_pool)),), (s,)) for s in sources]
        
        # 5. Direct lever effects: each lever in the pool is a candidate with
        #    probability edge_prob.
        terms += [Term(coef(), (a,), ()) for a in lever_pool if rng.random() < c.edge_prob]
 
        mechanisms[i] = tuple(terms)
 
    # Start state: each variable uniform on [-k,k]
    start = tuple(float(x) for x in rng.integers(-c.coef_range, c.coef_range+1, c.n))
    # start = tuple(float(x) for x in rng.integers(-c.k, c.k+1, c.n))
    return Environment(c, order, tuple(mechanisms), start)


def step(env: Environment, state: tuple[float, ...], levers: tuple[float, ...]) -> tuple[float, ...]:
    k = env.config.k
    new = [0.0] * env.config.n
    for i in env.order:
        g = 0.0
        for term in env.mechanisms[i]:
            val = term.coef
            for l in term.levers:
                val *= levers[l]
            for j in term.vars:
                val *= state[i] if j == i else new[j]   # self: previous value; other: already-updated value
            g += val
        # round to get rid of flop noise
        new[i] = round(max(-k, min(k, state[i] + g)), 12)
    return tuple(new)


def _bfs(adjacency: dict[tuple[int, ...], set[tuple[int, ...]]], start: tuple[int, ...]) -> set[tuple[int, ...]]:
    seen = {start}
    frontier = [start]
    while frontier:
        s = frontier.pop()
        for nxt in adjacency.get(s, ()):
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def check_reachability(env: Environment) -> bool:
    """Weak reachability: every state reachable from start can also return to start.

    Assumes binary (0/1) levers. Builds the full transition graph over all
    (2k+1)^n states and 2^q lever settings, so cost is ~(2k+1)^n * 2^q.
    """
    n, k, q = env.config.n, env.config.k, env.config.q
    lever_settings = list(product((0, 1), repeat=q))

    forward: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    backward: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    for s in product(range(-k, k + 1), repeat=n):
        succs = {step(env, s, levers) for levers in lever_settings}
        forward[s] = succs
        for s2 in succs:
            backward.setdefault(s2, set()).add(s)

    reachable = _bfs(forward, env.start)
    can_return = _bfs(backward, env.start)
    return reachable <= can_return


def is_bidirectional(env: Environment) -> bool:
    """Necessary (not sufficient) condition for reachability: every variable's
    mechanism has a pure-lever term (no variable factor) that can push it up and
    a different pure-lever term that can push it down. Cheap structural check,
    no simulation. Only pure-lever terms are trusted here: a lever*variable
    term's sign depends on that variable's current (possibly negative) value,
    so it isn't guaranteed regardless of state the way a pure-lever term is."""
    for terms in env.mechanisms:
        pure_lever_terms = [t for t in terms if not t.vars]
        up_levers = {t.levers[0] for t in pure_lever_terms if t.coef > 0}
        down_levers = {t.levers[0] for t in pure_lever_terms if t.coef < 0}
        if not ((up_levers - down_levers) and (down_levers - up_levers)):
            return False
    return True


def generate_bidirectional_environment(config: EnvConfig, max_tries: int = 100000) -> Environment:
    """Retry generate_environment with seeds drawn from config.seed until is_bidirectional
    passes. Uses an RNG rather than config.seed+1, +2, ... so that nearby starting seeds
    don't converge on the same first-passing environment."""
    rng = np.random.default_rng(config.seed)
    for _ in range(max_tries):
        attempt_seed = int(rng.integers(0, 2**31))
        env = generate_environment(replace(config, seed=attempt_seed))
        if is_bidirectional(env):
            return env
    raise RuntimeError(f"no bidirectional environment found in {max_tries} tries")


class Episode:
    """The agent's only handle. Wraps env and step so the agent can only
    observe outcomes, never the hidden mechanisms."""

    def __init__(self, env: Environment, budget: int):
        self.env = env
        self.state = env.start
        self.budget = budget
        self.steps_used = 0
        self.history: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []  # (levers, resulting state, notes at that step)
        self.notes = ""  # the agent's own scratchpad; only this carries forward between turns

    def act(self, levers: tuple[int, ...]) -> tuple[int, ...]:
        if self.steps_used >= self.budget:
            raise RuntimeError("budget exhausted")
        self.state = step(self.env, self.state, levers)
        self.steps_used += 1
        self.history.append((levers, self.state, self.notes))
        return self.state

