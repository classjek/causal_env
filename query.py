from dataclasses import dataclass

from experiment import Environment


@dataclass(frozen=True)
class ObservationalQuery:
    # (variable, (numerator, denominator)) pairs; resulting value, previous state not given.
    # Exact fraction, not a float, for the same reason as target_previous below.
    observed: tuple[tuple[int, tuple[int, int]], ...]
    target_variable: int
    # Target's own previous value, disclosed so the answer is determined -- stored as an exact
    # (numerator, denominator) pair, not a float, so the oracle can constrain against it exactly
    # rather than against a float64-rounded approximation (which would make even the true
    # answer look inconsistent under strict equality).
    target_previous: tuple[int, int]
    source: str  # "real" (previous state drawn from the real trajectory) or "synthetic" (freshly drawn)
    witnessed: bool = False

    def __str__(self) -> str:
        obs = ", ".join(f"variable {v} is {num / den}" for v, (num, den) in self.observed)
        target_previous = self.target_previous[0] / self.target_previous[1]
        return (f"Given that variable {self.target_variable} was {target_previous} one step ago, "
                f"and that {obs}, what would you expect variable {self.target_variable} to be now?")


@dataclass(frozen=True)
class VariableInterventionQuery:
    state: tuple[float, ...]
    interventions: tuple[tuple[int, float], ...]  # (variable, forced value) pairs; need not be intervenable
    target_variable: int

    def __str__(self) -> str:
        forced = ", ".join(f"variable {v} to {x}" for v, x in self.interventions)
        return (f"If you forced {forced} directly (ignoring normal equations) while the state is "
                f"{self.state}, what would variable {self.target_variable} become?")


@dataclass(frozen=True)
class CounterfactualQuery:
    step: int                                      # the step whose action is hypothetically changed
    interventions: tuple[tuple[int, float], ...]   # what you would have forced instead, at `step`
    variable: int                                  # target variable
    step_depth: int                                # how many steps after `step` the question is asked about

    def __str__(self) -> str:
        forced = ", ".join(f"variable {v} to {x}" for v, x in self.interventions)
        return (f"At step {self.step}, if you had forced {forced} instead of what you actually did "
                f"-- with every action you took at every other step staying exactly as it really happened, "
                f"and any other variable you also forced at step {self.step} keeping its real value -- "
                f"what would variable {self.variable} have become {self.step_depth} step(s) later?")


@dataclass(frozen=True)
class AffectsQuery:
    cause_variable: int
    effect_variable: int
    witnessed: bool = False

    def __str__(self) -> str:
        return f"Does variable {self.cause_variable} affect variable {self.effect_variable}?"


def _graph_edges(env: Environment) -> dict[int, set[int]]:
    """Forward adjacency of the per-step mechanism graph: j -> i whenever j (other than
    i's own previous value) appears in a term of i's equation."""
    edges: dict[int, set[int]] = {i: set() for i in range(env.config.n)}
    for i, terms in enumerate(env.mechanisms):
        for t in terms:
            for j in t.vars:
                if j != i:
                    edges[j].add(i)
    return edges


def graph_distance(env: Environment, source: int, target: int) -> int | None:
    """Shortest number of edges from source to target in env's mechanism graph, or
    None if no directed path exists."""
    if source == target:
        return 0
    edges = _graph_edges(env)
    seen = {source}
    frontier = [source]
    dist = 0
    while frontier:
        dist += 1
        nxt = []
        for u in frontier:
            for v in edges[u]:
                if v == target:
                    return dist
                if v not in seen:
                    seen.add(v)
                    nxt.append(v)
        frontier = nxt
    return None


def ancestors(env: Environment, v: int) -> set[int]:
    """All variables with a directed path to v (not including v itself)."""
    edges = _graph_edges(env)
    reverse: dict[int, set[int]] = {i: set() for i in range(env.config.n)}
    for u, vs in edges.items():
        for w in vs:
            reverse[w].add(u)
    seen: set[int] = set()
    frontier = [v]
    while frontier:
        u = frontier.pop()
        for p in reverse[u]:
            if p not in seen:
                seen.add(p)
                frontier.append(p)
    return seen


def parents(env: Environment, i: int) -> set[int]:
    """Direct (one-hop) parents of i: other variables referenced in i's own mechanism."""
    return {j for t in env.mechanisms[i] for j in t.vars if j != i}


def confounding_class(env: Environment, x: int, y: int) -> str:
    """Structural relationship between variables x and y: 'unrelated', 'causal' (directed
    path, no common ancestor), 'confound' (common ancestor, no directed path), or 'both'."""
    directed = graph_distance(env, x, y) is not None or graph_distance(env, y, x) is not None
    common_cause = bool((ancestors(env, x) & ancestors(env, y)) - {x, y})
    if directed and common_cause:
        return "both"
    if directed:
        return "causal"
    if common_cause:
        return "confound"
    return "unrelated"


def _input_tuple(prompt: str, cast=float) -> tuple:
    return tuple(cast(x) for x in input(prompt).split(","))


def _input_pairs(prompt: str) -> tuple[tuple[int, float], ...]:
    raw = input(prompt).strip()
    if not raw:
        return ()
    pairs = []
    for chunk in raw.split(","):
        idx, val = chunk.split(":")
        pairs.append((int(idx), float(val)))
    return tuple(pairs)


def _input_bool(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("y", "yes", "true", "1")


def build_observational_query() -> ObservationalQuery:
    raw = _input_pairs("Observed (idx:value, comma-separated): ")
    observed = tuple((i, x.as_integer_ratio()) for i, x in raw)
    target_variable = int(input("Target variable index: "))
    target_prev = float(input("Target variable's previous value: ")).as_integer_ratio()
    source = input("Source (real/synthetic): ").strip() or "synthetic"
    return ObservationalQuery(observed, target_variable, target_prev, source)


def build_variable_intervention_query() -> VariableInterventionQuery:
    state = _input_tuple("State (comma-separated): ", float)
    interventions = _input_pairs("Interventions (idx:value, comma-separated): ")
    target_variable = int(input("Target variable index: "))
    return VariableInterventionQuery(state, interventions, target_variable)


def build_counterfactual_query() -> CounterfactualQuery:
    step_idx = int(input("Step index being changed: "))
    interventions = _input_pairs("Alternate interventions (idx:value, comma-separated): ")
    variable = int(input("Target variable index: "))
    step_depth = int(input("Step depth (steps after the changed step): "))
    return CounterfactualQuery(step_idx, interventions, variable, step_depth)


def build_affects_query() -> AffectsQuery:
    cause_variable = int(input("Cause variable index: "))
    effect_variable = int(input("Effect variable index: "))
    return AffectsQuery(cause_variable, effect_variable)
