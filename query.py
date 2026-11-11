from dataclasses import dataclass 

@dataclass(frozen=True)
class AssociationQuery:
    observed_variable: int
    observed_value: float
    target_variable: int

    def __str__(self) -> str: 
        return (f"Given that variable {self.observed_variable} happens to be {self.observed_value}, what would you expect variable {self.target_variable} to be?")

@dataclass(frozen=True)
class LeverInterventionQuery: 
    state: tuple[float, ...]
    levers: tuple[int, ...]
    variable: int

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

    def __str__(self) -> str:
        return (f"Does {self.cause_kind} {self.cause_index} affect variable {self.effect}?")