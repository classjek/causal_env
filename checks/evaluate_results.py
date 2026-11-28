"""Evaluate a saved agent-run results file (from scripts/run_agent.py) with the oracle.
Takes just the results path -- the episode it belongs to is already recorded inside the
results file itself, so this loads everything it needs automatically. For each numeric
answer, checks whether it's consistent with the real history within EPS; for Affects,
checks exact agreement (no eps, since the answer is boolean). Prints a summary, then the
full detail for every question."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from persist import load_episode, load_results
from query import ObservationalQuery, VariableInterventionQuery, CounterfactualQuery, AffectsQuery
from oracle import evalObservational, evalVariableIntervention, evalCounterfactual, evalAffects

EPS = 0.01
TIMEOUT_MS = 30_000


def _oracle_consistent(ep, query, model_answer):
    if isinstance(query, ObservationalQuery):
        return evalObservational(ep, query, model_answer, TIMEOUT_MS, EPS)
    if isinstance(query, VariableInterventionQuery):
        return evalVariableIntervention(ep, query, model_answer, TIMEOUT_MS, EPS)
    if isinstance(query, CounterfactualQuery):
        return evalCounterfactual(ep, query, model_answer, TIMEOUT_MS, EPS)
    if isinstance(query, AffectsQuery):
        return evalAffects(ep, query, model_answer, TIMEOUT_MS)
    raise TypeError(f"unknown query type: {type(query)}")


def evaluate(results_path: str) -> None:
    data = load_results(results_path)
    ep = load_episode(data["episode_path"])
    print(f"loaded {results_path} ({len(data['records'])} questions), "
          f"episode {data['episode_path']} (n={data['n']}, drift={data['drift']}, model={data['model']})", flush=True)

    summary: dict[str, dict[str, int]] = {}
    details = []

    for record in data["records"]:
        query = record["query"]
        true_answer = record["true_answer"]
        model_answer = record["model_answer"]
        qtype = record["type"]

        close = (model_answer == true_answer) if isinstance(true_answer, bool) else (abs(model_answer - true_answer) <= EPS)
        consistent = _oracle_consistent(ep, query, model_answer)

        s = summary.setdefault(qtype, {"total": 0, "close_to_true": 0, "consistent": 0, "inconsistent": 0, "timeout": 0})
        s["total"] += 1
        s["close_to_true"] += int(close)
        if consistent is None:
            s["timeout"] += 1
        elif consistent:
            s["consistent"] += 1
        else:
            s["inconsistent"] += 1

        details.append({
            "type": qtype, "question": record["question"], "true_answer": true_answer,
            "model_answer": model_answer, "close_to_true": close, "oracle_consistent": consistent,
        })

    print("\n=== summary ===", flush=True)
    for qtype, s in summary.items():
        print(f"{qtype}: {s['total']} questions, {s['close_to_true']} close to true (within eps={EPS}), "
              f"{s['consistent']} oracle-consistent, {s['inconsistent']} oracle-inconsistent, {s['timeout']} timed out", flush=True)

    print("\n=== details ===", flush=True)
    for d in details:
        print(f"\n[{d['type']}] {d['question']}", flush=True)
        print(f"  true={d['true_answer']}  model={d['model_answer']}  "
              f"close_to_true={d['close_to_true']}  oracle_consistent={d['oracle_consistent']}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python checks/evaluate_results.py <results_path>")
    evaluate(sys.argv[1])
