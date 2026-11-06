from experiment import EnvConfig, generate_bidirectional_environment
from agent import run_episode, ask
from visualize import draw

env = generate_bidirectional_environment(EnvConfig(n=2, k=7, q=4, edge_prob=0.40, max_parents=1, max_lever_parents=2, coef_range=5, seed=88))

draw(env, "run_agent.png")

episode = run_episode(env, budget=20, model="claude-haiku-4-5")

for levers, state, notes in episode.history:
    print(f"levers={levers} state={state}")
    # print(f"notes: {notes}\n")
print(f"notes: {episode.history[-1][2]}\n")



question = input("Enter the causal question: ")
answer = ask(episode, question, model="claude-opus-4-8")
print(f"Answer: {answer}")