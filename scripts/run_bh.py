import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiment import EnvConfig, generate_environment, Episode
from visualize import draw

DEFAULT_SEED = 188  # 599 is a good one
P = 0.5  # probability any given variable is intervenable

if (len(sys.argv) > 1):
    seed = int(sys.argv[1])
else:
    seed = DEFAULT_SEED


example = EnvConfig(n=5, k=400.0, p=0.70, edge_prob=0.4, max_parents=2, max_iv_parents=2, coef_range=3.0, seed=seed, drift=True)
ex_env = generate_environment(example)

draw(ex_env, "outputs/ex_env.png")

# ep = Episode(ex_env, budget=10)
# print(f"Starting state: {ep.state}")
# print(f"Intervenable: {ex_env.intervenable}")

# while(ep.budget - ep.steps_used > 0):
#     user_name = input("Next step (e.g. '0:2.5,2:-1' or blank for NI): ")
#     pairs = [p for p in user_name.split(",") if p.strip()]
#     interventions = {int(p.split(":")[0]): float(p.split(":")[1]) for p in pairs}
#     ep.act(interventions)
#     print(ep.history[-1][0], " -> ", ep.history[-1][1], f"Remaining budget: {ep.budget - ep.steps_used}")

