from experiment import EnvConfig, generate_environment, Episode
from oracle import enum_models
from visualize import draw
import sys
import time 

DEFAULT_SEED = 87

if (len(sys.argv) > 1):
    seed = int(sys.argv[1])
else:
    seed = DEFAULT_SEED
    

example = EnvConfig(n=3, k=100.0, q=4, edge_prob=0.30, max_parents=1, max_lever_parents=2, coef_range=3.0, seed=seed)
ex_env = generate_environment(example)

draw(ex_env, "ex_env.png")

ep = Episode(ex_env, budget=10)
print(f"Starting state: {ep.state}")

while(ep.budget - ep.steps_used > 0): 
    user_name = input("Next step: ")
    ep.act(tuple(map(int, user_name.split(","))))
    print(ep.history[-1][0], " -> ", ep.history[-1][1], f"Remaining budget: {ep.budget - ep.steps_used}")

num_m = 100
start = time.time()
models = enum_models(ep, num_m)
print(f"Time to enumerate {num_m} satisfying models: {time.time() - start:.2f}s")

