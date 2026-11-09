from experiment import EnvConfig, generate_environment
from agent import run_episode, ask
from visualize import draw
import sys
import time

DEFAULT_SEED = 87

if (len(sys.argv) > 1):
    seed = int(sys.argv[1])
else:
    seed = DEFAULT_SEED

env = generate_environment(EnvConfig(n=2, k=100.0, q=3, edge_prob=0.35, max_parents=1, max_lever_parents=2, coef_range=3.0, seed=seed))

draw(env, "run_agent.png")

start = time.time()
episode = run_episode(env, budget=20, model="claude-haiku-4-5")
print(f"Interaction with budget={20} completed in {time.time()-start:.2f}s")

for levers, state, notes in episode.history:
    print(f"levers={levers} state={state}")
    # print(f"notes: {notes}\n")
print(f"notes: {episode.history[-1][2]}\n")


question = input("Enter the causal question: ")
answer = ask(episode, question, model="claude-opus-4-8")
print(f"Answer: {answer}")