"""Batch sweep: every (seed, drift) combination below, all via DeepSeek on Doubleword.
Each episode's experimentation runs live/real-time (unavoidable -- it's a sequential
tool-calling loop). Once every episode has finished, every episode's questions are combined
into ONE Doubleword batch job, submitted, and polled until it completes (up to 24h SLA, often
much faster), then split back out and saved per episode. Meant to be started once and left
running unattended -- every intermediate artifact (episodes, raw batch request/response
files, the batch id) is written to disk as soon as it exists, not just at the very end."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import time

import numpy as np
from openai import OpenAI

from experiment import EnvConfig, generate_environment
from agent import run_episode, _build_answer_tool
from persist import save_episode, save_messages, save_results, load_episode, load_messages, _query_to_dict, _query_from_dict
from sample_queries import (
    sample_observational, sample_variable_intervention, sample_counterfactual, all_affects_queries,
)

SEEDS = list(range(1, 11))
DRIFT_VALUES = [True, False]
BUDGET = 150
MIN_STEPS = 70
MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MODEL = f"openai/{MODEL_ID}"
API_BASE = "https://api.doubleword.ai/v1"
API_KEY = os.environ["DOUBLEWORD_API_KEY"]
NUM_QUESTIONS_PER_TYPE = 5
POLL_SECONDS = 60

BASE_CONFIG = dict(n=5, k=400.0, p=0.5, edge_prob=0.4, max_parents=2, max_iv_parents=2, coef_range=3.0)

EPISODES_DIR = Path(__file__).resolve().parent.parent / "episodes"
BATCH_DIR = EPISODES_DIR / "batch"
BATCH_DIR.mkdir(parents=True, exist_ok=True)


def run_name(seed: int, drift: bool) -> str:
    return f"sweep_seed{seed}_drift{int(drift)}"


def _existing_episode_path(name: str) -> Path | None:
    matches = sorted(EPISODES_DIR.glob(f"{name}_*steps.json"))
    matches = [p for p in matches if "_messages" not in p.name and "_results" not in p.name]
    return matches[0] if matches else None


def run_one_episode(seed: int, drift: bool):
    """Returns the run dict, or None if this episode failed (so the sweep can skip it and
    keep going) -- or, if a saved episode for this (seed, drift) already exists on disk,
    loads that instead of re-running (and re-paying for) it."""
    name = run_name(seed, drift)

    existing = _existing_episode_path(name)
    if existing is not None:
        episode = load_episode(existing)
        messages_path = EPISODES_DIR / existing.name.replace("steps.json", "steps_messages.json")
        messages = load_messages(messages_path)
        print(f"[{name}] already saved ({episode.steps_used} steps) at {existing}, skipping re-run", flush=True)
        return {"name": name, "episode_path": existing, "messages_path": messages_path, "episode": episode, "messages": messages}

    env = generate_environment(EnvConfig(seed=seed, drift=drift, **BASE_CONFIG))
    start = time.time()
    try:
        episode, messages = run_episode(
            env, budget=BUDGET, model=MODEL, api_base=API_BASE, api_key=API_KEY, min_steps=MIN_STEPS,
        )
    except Exception as e:
        print(f"[{name}] FAILED during experimentation ({e!r}), skipping this episode", flush=True)
        return None

    episode_path = EPISODES_DIR / f"{name}_{episode.steps_used}steps.json"
    messages_path = EPISODES_DIR / f"{name}_{episode.steps_used}steps_messages.json"
    save_episode(episode, episode_path)
    save_messages(messages, messages_path)
    print(f"[{name}] ran {episode.steps_used}/{BUDGET} steps in {time.time()-start:.1f}s, saved to {episode_path}", flush=True)
    return {"name": name, "episode_path": episode_path, "messages_path": messages_path, "episode": episode, "messages": messages}


def sample_all_questions(episode, rng):
    """Returns list of (label, query, true_answer, kind)."""
    env = episode.env
    out = []

    for _ in range(NUM_QUESTIONS_PER_TYPE):
        q, true = sample_observational(episode, rng)
        out.append(("Observational", q, true, "numeric"))

    for _ in range(NUM_QUESTIONS_PER_TYPE):
        q, true = sample_variable_intervention(episode, rng)
        out.append(("VariableIntervention", q, true, "numeric"))

    tries, found = 0, 0
    while found < NUM_QUESTIONS_PER_TYPE and tries < 4 * NUM_QUESTIONS_PER_TYPE:
        tries += 1
        result = sample_counterfactual(episode, rng)
        if result is None:
            continue
        found += 1
        q, true = result
        out.append(("Counterfactual", q, true, "numeric"))

    affects_pool = all_affects_queries(env)
    idx = rng.choice(len(affects_pool), size=min(NUM_QUESTIONS_PER_TYPE, len(affects_pool)), replace=False)
    for i in idx:
        q, true = affects_pool[i]
        out.append(("Affects", q, true, "boolean"))

    return out


def build_batch_requests(runs):
    """Returns (jsonl_lines, index). index[custom_id] = metadata needed to route the
    answer back to the right episode/question once the batch comes back."""
    lines = []
    index = {}
    for run in runs:
        name, episode, messages = run["name"], run["episode"], run["messages"]
        rng = np.random.default_rng((episode.env.config.seed, int(episode.env.config.drift)))
        questions = sample_all_questions(episode, rng)
        k = episode.env.config.k
        for qi, (label, query, true_answer, kind) in enumerate(questions):
            custom_id = f"{name}__{qi}"
            question_text = str(query)
            convo = messages + [{"role": "user", "content": question_text}]
            tool = _build_answer_tool(kind, k if kind == "numeric" else None)
            body = {
                "model": MODEL_ID,
                "messages": convo,
                "tools": [tool],
                "tool_choice": {"type": "function", "function": {"name": "answer"}},
            }
            lines.append(json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}))
            index[custom_id] = {
                "name": name, "label": label, "kind": kind, "true_answer": true_answer,
                "question": question_text, "query": _query_to_dict(query),
                "episode_path": str(run["episode_path"]),
            }
    return lines, index


def submit_batch(client: OpenAI, lines: list[str]) -> str:
    jsonl_path = BATCH_DIR / f"requests_{int(time.time())}.jsonl"
    jsonl_path.write_text("\n".join(lines) + "\n")
    with open(jsonl_path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h")
    (BATCH_DIR / "last_batch_id.txt").write_text(batch.id)
    print(f"Submitted batch {batch.id} ({len(lines)} questions, input file {uploaded.id}), saved to {jsonl_path}", flush=True)
    return batch.id


def poll_batch(client: OpenAI, batch_id: str):
    while True:
        batch = client.batches.retrieve(batch_id)
        print(f"batch {batch_id} status: {batch.status} ({time.strftime('%H:%M:%S')})", flush=True)
        if batch.status in ("completed", "failed", "expired", "cancelled"):
            return batch
        time.sleep(POLL_SECONDS)


def download_and_save_raw(client: OpenAI, batch) -> list[dict]:
    lines = []
    if batch.output_file_id:
        text = client.files.content(batch.output_file_id).text
        (BATCH_DIR / f"output_{batch.id}.jsonl").write_text(text)
        lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    if getattr(batch, "error_file_id", None):
        error_text = client.files.content(batch.error_file_id).text
        (BATCH_DIR / f"errors_{batch.id}.jsonl").write_text(error_text)
        print(f"WARNING: batch had errors, saved to errors_{batch.id}.jsonl", flush=True)
    return lines


def parse_answer(result_line: dict):
    """Returns (model_answer, reasoning) or (None, None) if this one failed."""
    if result_line.get("error"):
        return None, None
    body = result_line.get("response", {}).get("body", {})
    choices = body.get("choices", [])
    if not choices:
        return None, None
    message = choices[0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return None, None
    try:
        args = json.loads(calls[0]["function"]["arguments"])
        answer = args["value"] if "value" in args else args["affects"]
        return answer, message.get("reasoning_content")
    except (KeyError, ValueError, json.JSONDecodeError):
        return None, None


def main():
    attempted = [run_one_episode(seed, drift) for seed in SEEDS for drift in DRIFT_VALUES]
    runs = [r for r in attempted if r is not None]
    failed = len(attempted) - len(runs)
    if failed:
        print(f"{failed}/{len(attempted)} episodes failed and were skipped -- proceeding with the {len(runs)} that succeeded", flush=True)

    lines, index = build_batch_requests(runs)
    print(f"Built {len(lines)} question requests across {len(runs)} episodes", flush=True)
    (BATCH_DIR / "index.json").write_text(json.dumps(index, indent=2))

    client = OpenAI(base_url=API_BASE, api_key=API_KEY)
    batch_id = submit_batch(client, lines)
    batch = poll_batch(client, batch_id)

    if batch.status != "completed":
        print(f"Batch ended with status={batch.status}, not 'completed' -- check {BATCH_DIR} for raw files.", flush=True)

    result_lines = download_and_save_raw(client, batch)
    print(f"Downloaded {len(result_lines)} result lines", flush=True)

    by_episode: dict[str, list] = {run["name"]: [] for run in runs}
    for result_line in result_lines:
        custom_id = result_line["custom_id"]
        meta = index[custom_id]
        answer, reasoning = parse_answer(result_line)
        by_episode[meta["name"]].append((meta, answer, reasoning))

    for run in runs:
        records = []
        for meta, answer, reasoning in by_episode[run["name"]]:
            if answer is None:
                print(f"  [{run['name']}] WARNING: no usable answer for '{meta['question']}', skipping", flush=True)
                continue
            query = _query_from_dict(meta["query"])
            records.append((query, meta["true_answer"], answer, reasoning))
        results_path = EPISODES_DIR / f"{run['name']}_{run['episode'].steps_used}steps_results.json"
        save_results(records, results_path, run["episode"].env, run["episode_path"], MODEL)
        print(f"[{run['name']}] saved {len(records)} question results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
