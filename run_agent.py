from experiment import EnvConfig, generate_bidirectional_environment
from agent import run_episode, ask
from visualize import draw

env = generate_bidirectional_environment(EnvConfig(n=4, k=10, q=3, edge_prob=0.5, max_parents=2, max_lever_parents=2, coef_range=5, seed=88))

draw(env, "run_agent.png")

episode = run_episode(env, budget=20, model="claude-haiku-4-5")

for levers, state, notes in episode.history:
    print(f"levers={levers} state={state}")
    print(f"notes: {notes}\n")


question = input("Enter the causal question: ")
answer = ask(episode, question, model="claude-opus-4-8")
print(f"Answer: {answer}")