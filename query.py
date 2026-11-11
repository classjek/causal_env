from dataclasses import dataclass 

@dataclass(frozen=True)
class AssociationQuery:
    observed_variable: int
    observed_value: float
    target_variable: int
    witnessed: bool = False

    def __str__(self) -> str: 
        return (f"Given that variable {self.observed_variable} happens to be {self.observed_value}, what would you expect variable {self.target_variable} to be?")

@dataclass(frozen=True)
class LeverInterventionQuery: 
    state: tuple[float, ...]
    levers: tuple[int, ...]
    variable: int
    witnessed: bool = False

    def __str__(self) -> str: 
        return (f"If the state is {self.state} and you set levers to {self.levers}, what does variable {self.variable} become?")

@dataclass(frozen=True)
class VariableInterventionQuery: 
    state: tuple[float, ...]
    forced_variable: int
    forced_value: float
    target_variable: int

    def __str__(self) -> str: 
        return (f"If variable {self.forced_variable} were forced to {self.forced_value} directly (ignoring its normal equation) while the state is {self.state}, what would variable {self.target_variable} become?")

@dataclass(frozen=True)
class CounterfactualQuery: 
    step: int
    levers: tuple[int, ...]
    variable: int
    step_depth: int

    # possibly a bit unclear
    def __str__(self) -> str: 
        return (f"At step {self.step}, if you had set levers to {self.levers} instead of what you actually did, what would variable {self.variable} have become?")

@dataclass(frozen=True)
class AffectsQuery:
    cause_kind: str  # lever or variable
    cause_index: int
    effect: int
    witnessed: bool = False

    def __str__(self) -> str:
        return (f"Does {self.cause_kind} {self.cause_index} affect variable {self.effect}?")


def _input_tuple(prompt: str, cast=float) -> tuple:
    return tuple(cast(x) for x in input(prompt).split(","))


def _input_bool(prompt: str) -> bool:
    return input(prompt).strip().lower() in ("y", "yes", "true", "1")


def build_association_query() -> AssociationQuery:
    observed_variable = int(input("Observed variable index: "))
    observed_value = float(input("Observed value: "))
    target_variable = int(input("Target variable index: "))
    return AssociationQuery(observed_variable, observed_value, target_variable)


def build_lever_intervention_query() -> LeverInterventionQuery:
    state = _input_tuple("State (comma-separated): ", float)
    levers = _input_tuple("Levers (comma-separated): ", int)
    variable = int(input("Target variable index: "))
    return LeverInterventionQuery(state, levers, variable)


def build_variable_intervention_query() -> VariableInterventionQuery:
    state = _input_tuple("State (comma-separated): ", float)
    forced_variable = int(input("Forced variable index: "))
    forced_value = float(input("Forced value: "))
    target_variable = int(input("Target variable index: "))
    return VariableInterventionQuery(state, forced_variable, forced_value, target_variable)


def build_counterfactual_query() -> CounterfactualQuery:
    step = int(input("Step index: "))
    levers = _input_tuple("Alternate levers (comma-separated): ", int)
    variable = int(input("Target variable index: "))
    return CounterfactualQuery(step, levers, variable)


def build_affects_query() -> AffectsQuery:
    cause_kind = input("Cause kind (lever/variable): ").strip()
    cause_index = int(input("Cause index: "))
    effect = int(input("Effect variable index: "))
    return AffectsQuery(cause_kind, cause_index, effect)