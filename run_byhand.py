from experiment import EnvConfig, generate_environment, generate_bidirectional_environment, Episode
from visualize import draw

example = EnvConfig(n=2, k=7, q=4, edge_prob=0.35, max_parents=1, max_lever_parents=2, coef_range=5, seed=87)
ex_env = generate_bidirectional_environment(example)

draw(ex_env, "ex_env.png")

ep = Episode(ex_env, budget=10)
print(f"Starting state: {ep.state}")


# while(ep.budget - ep.steps_used > 0): 
#     user_name = input("Next step: ")
#     ep.act(tuple(map(int, user_name.split(","))))
#     print(ep.history[-1])
