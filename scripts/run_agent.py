"""Run a real agent through an episode for a fixed budget, ask it a batch of sampled
causal questions at the end (continuing the same real conversation), then save the
episode for later testing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import time

import numpy as np

from experiment import EnvConfig, generate_environment
from agent import run_episode, ask_structured
from persist import save_episode, save_messages, save_results, load_episode, load_messages
from visualize import draw
from sample_queries import (
    sample_observational, sample_variable_intervention, sample_counterfactual, all_affects_queries,
)

DEFAULT_SEED = 188 # was 87
BUDGET = 150 #200 was good
MIN_STEPS = 70  # floor to keep oracle-check history from being too short to resolve
MODEL = "claude-haiku-4-5"
NUM_QUESTIONS_PER_TYPE = 5  # for the three sampled query types; Affects is exhaustive

parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int, nargs="?", default=DEFAULT_SEED)
# Default is a fresh run. Pass --resume STEPS to skip experimentation entirely and reuse a
# previously saved episode + real conversation instead -- re-seeding the RNG with the same
# seed reproduces the exact same questions, so this is for re-asking the same batch under a
# changed ask_structured (e.g. to see if a prompt/schema fix changes the answers). STEPS must
# match the saved episode's step count.
parser.add_argument("--resume", type=int, default=None, metavar="STEPS")
args = parser.parse_args()

seed = args.seed
RESUME = args.resume is not None
RESUME_STEPS = args.resume

if RESUME:
    path = f"episodes/seed{seed}_{RESUME_STEPS}steps.json"
    messages_path = f"episodes/seed{seed}_{RESUME_STEPS}steps_messages.json"
    episode = load_episode(path)
    messages = load_messages(messages_path)
    env = episode.env
    print(f"Resumed episode from {path} ({episode.steps_used} steps) and conversation from {messages_path}", flush=True)
else:
    env = generate_environment(EnvConfig(
        n=5, k=100.0, p=0.5, edge_prob=0.4, max_parents=2, max_iv_parents=2,
        coef_range=3.0, seed=seed, drift=True,
    ))

    draw(env, f"outputs/run_agent_{seed}.png")

    start = time.time()
    episode, messages = run_episode(env, budget=BUDGET, model=MODEL, min_steps=MIN_STEPS)
    print(f"Ran {episode.steps_used}/{BUDGET} steps in {time.time() - start:.2f}s")

    path = f"episodes/seed{seed}_{episode.steps_used}steps.json"
    save_episode(episode, path)
    print(f"Saved to {path}")

    messages_path = f"episodes/seed{seed}_{episode.steps_used}steps_messages.json"
    save_messages(messages, messages_path)
    print(f"Saved real conversation to {messages_path}")

rng = np.random.default_rng(seed)
records: list[tuple[object, float | bool, float | bool, str | None]] = []


def ask_and_report(label: str, query, true_answer, kind: str) -> None:
    question = str(query)
    k = env.config.k if kind == "numeric" else None
    answer, reasoning = ask_structured(messages, question, kind, model=MODEL, k=k)
    print(f"\n[{label}] {question}", flush=True)
    print(f"  true={true_answer} model={answer}", flush=True)
    records.append((query, true_answer, answer, reasoning))


print("\n=== Observational ===", flush=True)
for _ in range(NUM_QUESTIONS_PER_TYPE):
    q, true = sample_observational(episode, rng)
    ask_and_report("Observational", q, true, "numeric")

print("\n=== VariableIntervention ===", flush=True)
for _ in range(NUM_QUESTIONS_PER_TYPE):
    q, true = sample_variable_intervention(episode, rng)
    ask_and_report("VariableIntervention", q, true, "numeric")

print("\n=== Counterfactual ===", flush=True)
for _ in range(NUM_QUESTIONS_PER_TYPE):
    result = sample_counterfactual(episode, rng)
    if result is None:
        print("\n  (skipped: not enough history for a valid step/depth)", flush=True)
        continue
    q, true = result
    ask_and_report("Counterfactual", q, true, "numeric")

print("\n=== Affects (5 random of all possible pairs) ===", flush=True)
affects_pool = all_affects_queries(env)
affects_sample_idx = rng.choice(len(affects_pool), size=min(NUM_QUESTIONS_PER_TYPE, len(affects_pool)), replace=False)
for idx in affects_sample_idx:
    q, true = affects_pool[idx]
    ask_and_report("Affects", q, true, "boolean")

suffix = "_v2" if RESUME else ""
results_path = f"episodes/seed{seed}_{episode.steps_used}steps_results{suffix}.json"
save_results(records, results_path, env, path, MODEL)
print(f"\nSaved {len(records)} question results to {results_path}")
