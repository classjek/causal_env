"""Run a single agent experimentation session through Doubleword's OpenAI-compatible
endpoint (DeepSeek V4.1 Flash 1017), then ask it the same batch of sampled causal
questions run_agent.py asks, continuing the same real conversation. No batching --
synchronous calls, same as run_agent.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import os
import time

import numpy as np

from experiment import EnvConfig, generate_environment
from agent import run_episode, ask_structured
from persist import save_episode, save_messages, save_results, load_episode, load_messages
from visualize import draw
from sample_queries import (
    sample_observational, sample_variable_intervention, sample_counterfactual, all_affects_queries,
)

SEED = 188
BUDGET = 250  # matches run_agent.py
MIN_STEPS = 70  # floor to keep oracle-check history from being too short to resolve
MODEL = "openai/deepseek-ai/DeepSeek-V4.1-Flash-1017"
API_BASE = "https://api.doubleword.ai/v1"
API_KEY = os.environ["DOUBLEWORD_API_KEY"]
NUM_QUESTIONS_PER_TYPE = 5  # matches run_agent.py

# Default is a fresh run. Pass --resume STEPS to skip experimentation entirely and reuse
# the already-saved episode/conversation from this seed instead of running (and paying for)
# a fresh one. STEPS must match the saved episode's step count.
parser = argparse.ArgumentParser()
parser.add_argument("--resume", type=int, default=None, metavar="STEPS")
args = parser.parse_args()

RESUME = args.resume is not None
RESUME_STEPS = args.resume

if RESUME:
    path = f"episodes/doubleword_seed{SEED}_{RESUME_STEPS}steps.json"
    messages_path = f"episodes/doubleword_seed{SEED}_{RESUME_STEPS}steps_messages.json"
    episode = load_episode(path)
    messages = load_messages(messages_path)
    env = episode.env
    print(f"Resumed episode from {path} ({episode.steps_used} steps) and conversation from {messages_path}", flush=True)
else:
    env = generate_environment(EnvConfig(
        n=5, k=400.0, p=0.7, edge_prob=0.4, max_parents=2, max_iv_parents=2,
        coef_range=3.0, seed=SEED, drift=True,
    ))

    draw(env, f"outputs/run_agent_doubleword_{SEED}.png")

    start = time.time()
    episode, messages = run_episode(env, budget=BUDGET, model=MODEL, api_base=API_BASE, api_key=API_KEY, min_steps=MIN_STEPS)
    print(f"Ran {episode.steps_used}/{BUDGET} steps in {time.time() - start:.2f}s", flush=True)

    path = f"episodes/doubleword_seed{SEED}_{episode.steps_used}steps.json"
    save_episode(episode, path)
    print(f"Saved to {path}", flush=True)

    messages_path = f"episodes/doubleword_seed{SEED}_{episode.steps_used}steps_messages.json"
    save_messages(messages, messages_path)
    print(f"Saved real conversation to {messages_path}", flush=True)

rng = np.random.default_rng(SEED)
records: list[tuple[object, float | bool, float | bool, str | None]] = []


def ask_and_report(label: str, query, true_answer, kind: str) -> None:
    question = str(query)
    k = env.config.k if kind == "numeric" else None
    answer, reasoning = ask_structured(messages, question, kind, model=MODEL, k=k, api_base=API_BASE, api_key=API_KEY)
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

results_path = f"episodes/doubleword_seed{SEED}_{episode.steps_used}steps_results.json"
save_results(records, results_path, env, path, MODEL)
print(f"\nSaved {len(records)} question results to {results_path}", flush=True)
