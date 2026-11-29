from z3 import *
from experiment import Episode
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery


_ROUND_TO = 9  # recorded history is rounded to this many decimal places before use, to
# absorb float64 rounding noise from the real (non-exact) arithmetic that produced it --
# coarse enough to swallow that noise, far finer than anything we actually distinguish
# between. Keeps history-matching an exact equality (fast for z3) instead of a per-step
# interval (which made every query far slower -- see git history for the discarded
# alternative that loosened the constraint instead of the data).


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
    no information about that variable's coefficients. S_t/S_tp1 are expected already rounded
    (see _ROUND_TO) so plain exact equality is safe and fast here."""
    constraints = []
    for i in range(n):
        if i in forced:
            continue
        g_i = _mechanism_expr(X1, X2, i, n, self_val=S_t[i], other_vals=S_tp1)
        raw = S_t[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        constraints.append(clipped == S_tp1[i])
    return constraints


def genAllConstraints(ep: Episode):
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
    ]

    # drift=False requires every term to include at least one intervenable variable;
    # bake that into the hypothesis space by zeroing any coefficient that would violate it.
    if not env.config.drift:
        iv = env.intervenable
        allConstraints.append([X1[i][j] == 0 for i in range(n) for j in range(n) if not iv[j]])
        allConstraints.append([X2[i][p] == 0 for i in range(n) for p in pairs if not (iv[p[0]] or iv[p[1]])])

    rounded_history = [(forced, tuple(round(v, _ROUND_TO) for v in state)) for forced, state in ep.history]
    rounded_start = tuple(round(v, _ROUND_TO) for v in ep.env.start)

    for t, (forced, state) in enumerate(rounded_history):
        prev_state = rounded_start if t == 0 else rounded_history[t - 1][1]
        allConstraints.append(addTransitionConstraints(X1, X2, prev_state, forced, state, vr, n))

    return (X1, X2), allConstraints


def enum_models(ep: Episode, num_m: int):
    n = ep.env.config.n
    pairs = _pairs(n)
    (X1, X2), constraints = genAllConstraints(ep)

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


def evalObservational(ep: Episode, query: ObservationalQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0) -> bool | None:
    """Pure observation, with the previous state itself unknown (not given, not forced):
    find out whether some previous state and some coefficients (consistent with real
    history) can make every observed variable land on its given value, and the target land
    on `answer`, all through each variable's own real equation."""
    n = ep.env.config.n
    vr = ep.env.config.k
    (X1, X2), constraints = genAllConstraints(ep)

    observed = dict(query.observed)
    target = query.target_variable

    prev = [Real(f"obs_prev_{i}") for i in range(n)]
    new = [Real(f"obs_new_{i}") for i in range(n)]

    answer_constraints = [And(-vr <= prev[i], prev[i] <= vr) for i in range(n)]
    for i in range(n):
        g_i = _mechanism_expr(X1, X2, i, n, self_val=prev[i], other_vals=new)
        raw = prev[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        answer_constraints.append(clipped == new[i])

    for idx, val in observed.items():
        answer_constraints.append(new[idx] == val)

    S = Solver()
    for group in constraints:
        S.add(*group)
    S.add(*answer_constraints)
    S.add(_answer_constraint(new[target], answer, eps))

    return _check(S, timeout_ms)


def evalVariableIntervention(ep: Episode, query: VariableInterventionQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0) -> bool | None:
    n = ep.env.config.n
    vr = ep.env.config.k
    (X1, X2), constraints = genAllConstraints(ep)

    S_t = query.state
    forced = dict(query.interventions)
    target = query.target_variable

    # unknowns for the hypothetical next state
    new = [Real(f"new_{i}") for i in range(n)]

    answer_constraints = []
    for i in range(n):
        if i in forced:
            clipped_force = max(-vr, min(vr, forced[i]))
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


def evalCounterfactual(ep: Episode, query: CounterfactualQuery, answer: float, timeout_ms: int | None = None, eps: float = 0.0) -> bool | None:
    """At query.step, replace what was really forced with query.interventions; keep every
    later step's real forcing unchanged ("all else the same"); replay forward step_depth
    steps under the same coefficients the real full history (including steps after `step`)
    already constrains. Needs the episode to have really reached step + step_depth already,
    since the later steps' real actions are what gets reused."""
    n = ep.env.config.n
    vr = ep.env.config.k
    (X1, X2), constraints = genAllConstraints(ep)

    step = query.step
    depth = query.step_depth
    if step < 0 or depth < 0 or step + depth >= len(ep.history):
        raise ValueError("episode history doesn't reach step + step_depth yet")

    pre_state = ep.env.start if step == 0 else ep.history[step - 1][1]

    answer_constraints = []
    prev = pre_state
    final = prev
    for k in range(depth + 1):
        forced = dict(query.interventions) if k == 0 else ep.history[step + k][0]
        new = [Real(f"cf_{step}_{k}_{i}") for i in range(n)]
        for i in range(n):
            if i in forced:
                clipped_force = max(-vr, min(vr, forced[i]))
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
