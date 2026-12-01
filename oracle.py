from fractions import Fraction

from z3 import *
from experiment import Episode
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery


def _pairs(n: int) -> list[tuple[int, int]]:
    """Unordered variable-index pairs (j, j2) with j <= j2; j == j2 covers a squared term."""
    return [(j, j2) for j in range(n) for j2 in range(j, n)]


def _mechanism_expr(X1, X2, i: int, n: int, self_val, other_vals):
    """g_i as a general degree-<=2 polynomial over the n variables: one unknown coefficient
    per single-variable term (X1) and per variable-pair term (X2). `self_val` is used for
    variable i's own factor (its previous value); `other_vals[j]` is used for every other
    variable's factor (its already-updated value)."""
    def val(j):
        return self_val if j == i else other_vals[j]

    terms = [X1[i][j] * val(j) for j in range(n)]
    terms += [X2[i][p] * val(p[0]) * val(p[1]) for p in _pairs(n)]
    return Sum(terms)


def addTransitionConstraints(X1, X2, S_t, forced: dict, S_tp1, vr: float, n: int):
    """One constraint per non-forced variable: its mechanism, evaluated at the real previous
    state, must reproduce what was actually observed. Forced variables are skipped entirely --
    their observed value came directly from the intervention, not the mechanism, so it carries
    no information about that variable's coefficients. S_t/S_tp1 are exact Fractions, so plain
    exact equality is safe and fast here -- no floating-point noise to absorb."""
    constraints = []
    for i in range(n):
        if i in forced:
            continue
        g_i = _mechanism_expr(X1, X2, i, n, self_val=S_t[i], other_vals=S_tp1)
        raw = S_t[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        constraints.append(clipped == S_tp1[i])
    return constraints


def _parent_cardinality_constraints(X1, X2, n: int, pairs, max_parents_cap: int):
    """EXPERIMENTAL, opt-in only: caps how many distinct other variables can appear
    (via any term, single or paired) in each variable's own equation. Approximates the real
    generator's max_parents cap, which the solver doesn't otherwise know about and which lets
    it use far more simultaneous parents than any real equation ever has. One boolean
    indicator per (equation, candidate-parent) pair; a plain integer sum of indicators (no
    need for z3's pseudo-boolean PbLe here, this is small and linear)."""
    constraints = []
    for i in range(n):
        indicators = []
        for j in range(n):
            if j == i:
                continue
            involved = [X1[i][j] != 0]
            involved += [X2[i][p] != 0 for p in pairs if j in p and i not in p]
            b = Bool(f"parent_{i}_{j}")
            constraints.append(b == Or(*involved))
            indicators.append(b)
        constraints.append(Sum([If(b, 1, 0) for b in indicators]) <= max_parents_cap)
    return constraints


def _acyclicity_constraints(X1, X2, n: int, pairs):
    """EXPERIMENTAL, opt-in only: one integer rank per variable; any nonzero coefficient
    requires the variable(s) it reads from to have a strictly lower rank than the variable
    it updates. Blocks the solver from choosing a hypothesis where two variables' same-step
    values depend on each other (directly or through a chain) -- a cycle real environments
    can never have (mechanisms always read already-updated EARLIER variables, by
    construction), but which otherwise lets z3 pick an answer out of an underdetermined loop
    rather than being genuinely constrained. Self-involving coefficients are already zeroed
    unconditionally elsewhere, so every live coefficient here already has a reader different
    from i -- no self-exemption logic is needed."""
    rank = [Int(f"rank_{i}") for i in range(n)]
    constraints = []
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            constraints.append(Implies(X1[i][j] != 0, rank[j] < rank[i]))
        for p in pairs:
            if i in p:
                continue
            a, b = p
            constraints.append(Implies(X2[i][p] != 0, And(rank[a] < rank[i], rank[b] < rank[i])))
    return constraints


def genAllConstraints(ep: Episode, max_parents_cap: int | None = None, acyclic: bool = False):
    env = ep.env
    n = env.config.n
    cr = env.config.coef_range
    vr = env.config.k
    pairs = _pairs(n)

    # Unknown coefficients: one per single-variable term, one per variable-pair term.
    X1 = [[Real(f"x1_{i}_{j}") for j in range(n)] for i in range(n)]
    X2 = [{p: Real(f"x2_{i}_{p[0]}_{p[1]}") for p in pairs} for i in range(n)]

    allConstraints = [
        [And(-cr <= X1[i][j], X1[i][j] <= cr) for i in range(n) for j in range(n)],
        [And(-cr <= X2[i][p], X2[i][p] <= cr) for i in range(n) for p in pairs],
        # The real generator never lets variable i's own previous value be a factor in its
        # own equation (sources/trigger_pool are always drawn from order[:pos], excluding i)
        # -- only the fixed, separate "+ previous value" persistence does that. Zero out
        # every coefficient that would multiply by variable i's own value within g_i.
        [X1[i][i] == 0 for i in range(n)],
        [X2[i][p] == 0 for i in range(n) for p in pairs if i in p],
    ]

    if env.config.drift:
        # drift=True: the generator only ever produces plain single-variable terms
        # (coef * source), never a variable-pair term -- zero out every X2 coefficient so
        # the oracle can't invent pair terms the true generator structurally never has.
        allConstraints.append([X2[i][p] == 0 for i in range(n) for p in pairs])
    else:
        # drift=False requires every term to include at least one intervenable variable;
        # bake that into the hypothesis space by zeroing any coefficient that would violate it.
        iv = env.intervenable
        allConstraints.append([X1[i][j] == 0 for i in range(n) for j in range(n) if not iv[j]])
        allConstraints.append([X2[i][p] == 0 for i in range(n) for p in pairs if not (iv[p[0]] or iv[p[1]])])

    if max_parents_cap is not None:
        allConstraints.append(_parent_cardinality_constraints(X1, X2, n, pairs, max_parents_cap))

    if acyclic:
        allConstraints.append(_acyclicity_constraints(X1, X2, n, pairs))

    for t, (forced, state) in enumerate(ep.history):
        prev_state = ep.env.start if t == 0 else ep.history[t - 1][1]
        allConstraints.append(addTransitionConstraints(X1, X2, prev_state, forced, state, vr, n))

    return (X1, X2), allConstraints


def enum_models(ep: Episode, num_m: int, acyclic: bool = True):
    n = ep.env.config.n
    pairs = _pairs(n)
    (X1, X2), constraints = genAllConstraints(ep, acyclic=acyclic)

    s = Solver()
    for group in constraints:
        s.add(*group)

    models = []
    for _ in range(num_m):
        if s.check() == sat:
            m = s.model()
            models.append(m)
            diffs = [X1[i][j] != m[X1[i][j]] for i in range(n) for j in range(n)]
            diffs += [X2[i][p] != m[X2[i][p]] for i in range(n) for p in pairs]
            s.add(Or(*diffs))
        else:
            print(f"Found {len(models)} possible models")
            break

    return models

def _answer_constraint(cell, answer: float, eps: float):
    """Exact equality when eps=0 (the default); an interval [answer-eps, answer+eps]
    otherwise. An interval is a looser constraint than equality, not a harder one -- still
    a single solver call, no need to check points inside the range individually."""
    if eps == 0:
        return cell == answer
    return And(cell >= answer - eps, cell <= answer + eps)


def _check(S: Solver, timeout_ms: int | None) -> bool | None:
    """True/False for sat/unsat; None if the solver couldn't decide within timeout_ms
    (timeout left unset means no limit)."""
    if timeout_ms is not None:
        S.set("timeout", timeout_ms)
    result = S.check()
    if result == unknown:
        return None
    return result == sat


def evalObservational(ep: Episode, query: ObservationalQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0, max_parents_cap: int | None = None, acyclic: bool = False) -> bool | None:
    """Observation with most of the previous state unknown (not given, not forced) -- except
    the target variable's own previous value, which the query discloses directly (otherwise
    it's a free parameter no other equation constrains, and the question has no determined
    answer even with the true mechanisms known exactly). Find out whether some previous state
    and some coefficients (consistent with real history) can make every observed variable
    land on its given value, the target's own previous value match what was disclosed, and
    the target land on `answer`, all through each variable's own real equation."""
    n = ep.env.config.n
    vr = Fraction(ep.env.config.k)
    (X1, X2), constraints = genAllConstraints(ep, max_parents_cap, acyclic)

    observed = dict(query.observed)
    target = query.target_variable

    prev = [Real(f"obs_prev_{i}") for i in range(n)]
    new = [Real(f"obs_new_{i}") for i in range(n)]

    answer_constraints = [And(-vr <= prev[i], prev[i] <= vr) for i in range(n)]
    answer_constraints.append(prev[target] == Fraction(*query.target_previous))
    for i in range(n):
        g_i = _mechanism_expr(X1, X2, i, n, self_val=prev[i], other_vals=new)
        raw = prev[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        answer_constraints.append(clipped == new[i])

    for idx, val in observed.items():
        answer_constraints.append(new[idx] == Fraction(*val))

    S = Solver()
    for group in constraints:
        S.add(*group)
    S.add(*answer_constraints)
    S.add(_answer_constraint(new[target], answer, eps))

    return _check(S, timeout_ms)


def evalVariableIntervention(ep: Episode, query: VariableInterventionQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0, max_parents_cap: int | None = None, acyclic: bool = False) -> bool | None:
    n = ep.env.config.n
    vr = Fraction(ep.env.config.k)
    (X1, X2), constraints = genAllConstraints(ep, max_parents_cap, acyclic)

    S_t = query.state
    forced = dict(query.interventions)
    target = query.target_variable

    # unknowns for the hypothetical next state
    new = [Real(f"new_{i}") for i in range(n)]

    answer_constraints = []
    for i in range(n):
        if i in forced:
            clipped_force = max(-vr, min(vr, Fraction(forced[i])))
            answer_constraints.append(new[i] == clipped_force)
            continue
        g_i = _mechanism_expr(X1, X2, i, n, self_val=S_t[i], other_vals=new)
        raw = S_t[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        answer_constraints.append(clipped == new[i])

    S = Solver()
    for group in constraints:
        S.add(*group)
    S.add(*answer_constraints)
    S.add(_answer_constraint(new[target], answer, eps))

    return _check(S, timeout_ms)


def evalCounterfactual(ep: Episode, query: CounterfactualQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0, max_parents_cap: int | None = None, acyclic: bool = False) -> bool | None:
    """At query.step, merge query.interventions into what was really forced: named variables
    take the hypothetical value, any other variable really forced at that step keeps its real
    value instead of reverting to evolving on its own. Keep every later step's real forcing
    unchanged ("all else the same"); replay forward step_depth steps under the same
    coefficients the real full history (including steps after `step`) already constrains.
    Needs the episode to have really reached step + step_depth already, since the later
    steps' real actions are what gets reused."""
    n = ep.env.config.n
    vr = Fraction(ep.env.config.k)
    (X1, X2), constraints = genAllConstraints(ep, max_parents_cap, acyclic)

    step = query.step
    depth = query.step_depth
    if step < 0 or depth < 0 or step + depth >= len(ep.history):
        raise ValueError("episode history doesn't reach step + step_depth yet")

    pre_state = ep.env.start if step == 0 else ep.history[step - 1][1]

    answer_constraints = []
    prev = pre_state
    final = prev
    for k in range(depth + 1):
        forced = {**ep.history[step][0], **dict(query.interventions)} if k == 0 else ep.history[step + k][0]
        new = [Real(f"cf_{step}_{k}_{i}") for i in range(n)]
        for i in range(n):
            if i in forced:
                clipped_force = max(-vr, min(vr, Fraction(forced[i])))
                answer_constraints.append(new[i] == clipped_force)
                continue
            g_i = _mechanism_expr(X1, X2, i, n, self_val=prev[i], other_vals=new)
            raw = prev[i] + g_i
            clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
            answer_constraints.append(clipped == new[i])
        prev = new
        final = new

    S = Solver()
    for group in constraints:
        S.add(*group)
    S.add(*answer_constraints)
    S.add(_answer_constraint(final[query.variable], answer, eps))

    return _check(S, timeout_ms)


def _direct_edge_possible(X1, X2, n: int, cause: int, effect: int):
    """z3 condition: cause appears, with a nonzero coefficient, directly in effect's own
    equation -- either alone or paired with some other variable. Does not search multi-hop
    paths through intermediate variables (see note in evalAffects)."""
    terms = [X1[effect][cause] != 0]
    for j2 in range(n):
        key = (cause, j2) if cause <= j2 else (j2, cause)
        terms.append(X2[effect][key] != 0)
    return Or(*terms)


def evalAffects(ep: Episode, query: AffectsQuery, claim: bool, timeout_ms: int | None = None) -> bool | None:
    """Is `claim` ('cause affects effect' if True, 'does not' if False) possible given
    history? Checked as a direct edge only: whether cause can appear with a nonzero
    coefficient in effect's own equation. Multi-hop (indirect) effects aren't searched yet --
    doing that properly would need an acyclicity constraint on the solved coefficients, which
    isn't in genAllConstraints, since the true topological order is unknown to the oracle."""
    n = ep.env.config.n
    (X1, X2), constraints = genAllConstraints(ep)
    edge = _direct_edge_possible(X1, X2, n, query.cause_variable, query.effect_variable)

    S = Solver()
    for group in constraints:
        S.add(*group)
    S.add(edge if claim else Not(edge))

    return _check(S, timeout_ms)
