from z3 import * 
from experiment import Episode
from query import AssociationQuery, LeverInterventionQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery


def addTransitionConstraints(X: list[list[list[ArithRef]]], S_t: list[int], l_t: list[int], S_tp1: list[int], vr: int, n: int, q: int): 
    constraints = []

    for i in range(n): 
        g_i = Sum(
            [X[i][j][k] * l_t[k] * (S_t[i] if j == i else S_tp1[j]) for j in range(n) for k in range(q)]
            + [X[i][n][k] * l_t[k] for k in range(q)]
        )
        # raw = (S_t[i] + g_i == S_tp1[i])
        raw = S_t[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        constraints.append(clipped == S_tp1[i])

    # add constraint to list 
    return constraints

def genAllConstraints(ep: Episode):
    env = ep.env
    allConstraints = []

    n = env.config.n
    q = env.config.q
    cr = env.config.coef_range

    # Generate matrices of each coefficients
    X = [ [ [ Real("x_%s_%s_%s" % (i, j, k)) for k in range(q) ] for j in range(n+1) ] for i in range(n) ]

    # Add constraints restricting coefficients to [-k,k]
    allConstraints.append([And(-cr <= X[i][j][k], X[i][j][k] <= cr) for i in range(n) for j in range(n+1) for k in range(q)])

    for i, elem in enumerate(ep.history):
        if i == 0: 
            allConstraints.append(addTransitionConstraints(X, S_t = ep.env.start, l_t = elem[0], S_tp1= elem[1], vr = env.config.k, n=n, q=q))
        else: 
            allConstraints.append(addTransitionConstraints(X, S_t = ep.history[i-1][1], l_t = elem[0], S_tp1= elem[1], vr = env.config.k, n=n, q=q))

    return X, allConstraints

def enum_models(ep: Episode, num_m: int):
    n = ep.env.config.n
    q = ep.env.config.q
    X, constraints = genAllConstraints(ep)

    s = Solver()
    for group in constraints:
        s.add(*group)

    models = []
    for _ in range(num_m):
        if s.check() == sat:
            m = s.model()
            models.append(m)
            s.add(Or(*[X[i][j][k] != m[X[i][j][k]] for i in range(n) for j in range(n+1) for k in range(q)]))
        else:
            print(f"Found {num_m} possible models")
            break

    return models

# bit of a tricky one
# def EvalAssociational(ep: Episode, query: AssociationQuery, answer: float):
#     n = ep.env.config.n
#     q = ep.env.config.q
#     X, constraints = genAllConstraints(ep)

#     S = Solver()

def evalLeverIntervention(ep: Episode, query: LeverInterventionQuery, answer: float):
    n = ep.env.config.n
    q = ep.env.config.q
    X, constraints = genAllConstraints(ep)

    # Add constraint representing the question and answer
    S_t = query.state
    l_t = query.levers
    var = query.variable
    S_tp1 = [None] * n

    vr = ep.env.config.k

    answer_constraints = []

    # unknowns for the hypothetical next state
    new = [Real(f"new_{i}") for i in range(n)]

    for i in range(n): 
        g_i = Sum(
            [X[i][j][k] * l_t[k] * (S_t[i] if j == i else new[j]) for j in range(n) for k in range(q)]
            + [X[i][n][k] * l_t[k] for k in range(q)]
        )
        raw = S_t[i] + g_i
        clipped = If(raw < -vr, -vr, If(raw > vr, vr, raw))
        answer_constraints.append(clipped == new[i])

    S = Solver()
    for group in constraints: 
        S.add(*group)
    S.add(*answer_constraints)
    S.add(new[var] == answer)

    return S.check() == sat