"""Save and reload a finished Episode's env config and history, the real live message
transcript, and a batch of asked questions and their answers, as JSON -- so a real agent
run can be tested, resumed for more questions, or analyzed later without re-querying the
model."""
import json
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from experiment import EnvConfig, Episode, generate_environment
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery, graph_distance


def _frac_to_pair(f: Fraction) -> list[int]:
    return [f.numerator, f.denominator]


def _pair_to_frac(pair: list[int]) -> Fraction:
    return Fraction(pair[0], pair[1])


def save_episode(ep: Episode, path: str | Path) -> None:
    data = {
        "config": {
            "n": ep.env.config.n,
            "k": ep.env.config.k,
            "p": ep.env.config.p,
            "edge_prob": ep.env.config.edge_prob,
            "max_parents": ep.env.config.max_parents,
            "max_iv_parents": ep.env.config.max_iv_parents,
            "coef_range": ep.env.config.coef_range,
            "seed": ep.env.config.seed,
            "drift": ep.env.config.drift,
        },
        "history": [
            [{str(k): v for k, v in interventions.items()}, [_frac_to_pair(v) for v in state]]
            for interventions, state in ep.history
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_episode(path: str | Path) -> Episode:
    data = json.loads(Path(path).read_text())
    config = EnvConfig(**data["config"])
    env = generate_environment(config)

    history = [
        ({int(k): v for k, v in interventions.items()}, tuple(_pair_to_frac(v) for v in state))
        for interventions, state in data["history"]
    ]

    ep = Episode(env, budget=len(history))
    ep.history = history
    ep.steps_used = len(history)
    ep.state = history[-1][1] if history else env.start
    return ep


def save_messages(messages: list[dict], path: str | Path) -> None:
    """The real live conversation (system prompt + every turn, including any reasoning
    text the model wrote), so a later, separate script can genuinely continue it instead
    of reconstructing a weaker, facts-only approximation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(messages, indent=2))


def load_messages(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


_QUERY_TYPES = {
    "ObservationalQuery": ObservationalQuery,
    "VariableInterventionQuery": VariableInterventionQuery,
    "CounterfactualQuery": CounterfactualQuery,
    "AffectsQuery": AffectsQuery,
}


def _touched_and_target(query) -> tuple[list[int], int]:
    if isinstance(query, ObservationalQuery):
        return [i for i, _ in query.observed], query.target_variable
    if isinstance(query, VariableInterventionQuery):
        return [i for i, _ in query.interventions], query.target_variable
    if isinstance(query, CounterfactualQuery):
        return [i for i, _ in query.interventions], query.variable
    if isinstance(query, AffectsQuery):
        return [query.cause_variable], query.effect_variable
    raise TypeError(f"unknown query type: {type(query)}")


def _query_metadata(env, query) -> dict:
    """Always a pure function of env + query -- never the only record of a fact, just
    convenient to have precomputed instead of re-deriving it later."""
    touched, target = _touched_and_target(query)
    distances = [d for t in touched if (d := graph_distance(env, t, target)) is not None]
    return {
        "num_touched": len(touched),
        "min_graph_distance": min(distances) if distances else None,
        "all_intervenable": all(env.intervenable[t] for t in touched),
    }


def _query_to_dict(query) -> dict:
    return {"type": type(query).__name__, "fields": asdict(query)}


def _query_from_dict(d: dict):
    cls = _QUERY_TYPES[d["type"]]
    fields = dict(d["fields"])
    if "observed" in fields:
        # Backward compatible with results saved before `observed` switched from a lossy
        # float to an exact (numerator, denominator) pair: old records store a plain number
        # here, new ones store a 2-element pair -- detect which and normalize to a pair
        # either way, so old saved data still loads instead of crashing.
        fields["observed"] = tuple(
            (i, tuple(val) if isinstance(val, (list, tuple)) else float(val).as_integer_ratio())
            for i, val in fields["observed"]
        )
    if "interventions" in fields:
        fields["interventions"] = tuple(tuple(pair) for pair in fields["interventions"])
    if "state" in fields:
        fields["state"] = tuple(fields["state"])
    if "target_previous" in fields:
        fields["target_previous"] = tuple(fields["target_previous"])
    return cls(**fields)


def save_results(records: list[tuple[object, float | bool, float | bool, str | None]], path: str | Path,
                  env, episode_path: str | Path, model: str) -> None:
    """records: list of (query, true_answer, model_answer, reasoning). query and model_answer
    are not recoverable any other way; true_answer is only irrecoverable for ObservationalQuery
    (its ground truth depends on a random previous state that's never kept), but we store
    it uniformly for all four types rather than special-case it. reasoning is the model's
    reasoning_content for that specific answer call, or None if the provider doesn't expose one."""
    data = {
        "episode_path": str(episode_path),
        "model": model,
        "n": env.config.n,
        "drift": env.config.drift,
        "records": [
            {
                "type": type(query).__name__.removesuffix("Query"),
                "question": str(query),
                "true_answer": true_answer,
                "model_answer": model_answer,
                "reasoning": reasoning,
                "query": _query_to_dict(query),
                "metadata": _query_metadata(env, query),
            }
            for query, true_answer, model_answer, reasoning in records
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_results(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text())
    for record in data["records"]:
        record["query"] = _query_from_dict(record["query"])
    return data
