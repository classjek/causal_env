"""Run the oracle check across every results file in episodes/ (or a glob pattern passed
as the first arg), and print a per-episode summary table plus an aggregate broken out by
drift. Reuses the same per-question logic as evaluate_results.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import glob

from persist import load_episode, load_results
from evaluate_results import _oracle_consistent, EPS

PATTERN = sys.argv[1] if len(sys.argv) > 1 else "episodes/sweep_*_results.json"


def summarize(results_path: str) -> dict:
    data = load_results(results_path)
    ep = load_episode(data["episode_path"])
    summary: dict[str, dict[str, int]] = {}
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
    return {"drift": data["drift"], "n": data["n"], "model": data["model"], "by_type": summary}


def main():
    paths = sorted(glob.glob(PATTERN))
    print(f"found {len(paths)} results files matching {PATTERN!r}", flush=True)

    all_summaries = {}
    for path in paths:
        print(f"\n=== {path} ===", flush=True)
        s = summarize(path)
        all_summaries[path] = s
        for qtype, counts in s["by_type"].items():
            print(f"  {qtype}: {counts}", flush=True)

    print("\n\n=== aggregate by drift ===", flush=True)
    for drift_value in (True, False):
        agg: dict[str, dict[str, int]] = {}
        n_episodes = 0
        for s in all_summaries.values():
            if s["drift"] != drift_value:
                continue
            n_episodes += 1
            for qtype, counts in s["by_type"].items():
                a = agg.setdefault(qtype, {"total": 0, "close_to_true": 0, "consistent": 0, "inconsistent": 0, "timeout": 0})
                for key in a:
                    a[key] += counts[key]
        print(f"\ndrift={drift_value} ({n_episodes} episodes):", flush=True)
        for qtype, counts in agg.items():
            print(f"  {qtype}: {counts}", flush=True)


if __name__ == "__main__":
    main()
