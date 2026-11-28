import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import time

from experiment import EnvConfig, generate_environment
from query import build_affects_query, build_observational_query, build_counterfactual_query, build_variable_intervention_query
from agent import run_episode, ask
from visualize import draw

DEFAULT_SEED = 134

if (len(sys.argv) > 1):
    seed = int(sys.argv[1])
else:
    seed = DEFAULT_SEED

env = generate_environment(EnvConfig(n=3, k=100.0, p=0.5, edge_prob=0.30, max_parents=1, max_iv_parents=2, coef_range=3.0, seed=seed))

draw(env, "outputs/run_agent.png")

start = time.time()
episode, messages = run_episode(env, budget=20, model="claude-haiku-4-5")
print(f"Interaction with budget={20} completed in {time.time()-start:.2f}s")

for interventions, state in episode.history:
    print(f"interventions={interventions} state={state}")


question = input("\nChoose a causal question type:\n  (As) Association\n  (VI) VariableIntervention\n  (C) Counterfactual\n  (Af) Affects\n> ")
match question:
    case 'As':
        print("Example: Given that variable {observed_variable} happens to be {observed_value}, what would you expect variable {target_variable} to be?")
        query = build_observational_query()
    case 'VI':
        print("Example: If variable {forced_variable} were forced to {forced_value} directly while the state is {state}, what would variable {target_variable} become?")
        query = build_variable_intervention_query()
    case 'C':
        print("Example: At step {step}, if you had set levers to {levers} instead, what would variable {variable} have become after {step_depth} steps?")
        query = build_counterfactual_query()
    case 'Af':
        print("Example: Does {cause_kind} {cause_index} affect variable {effect}?")
        query = build_affects_query()

print(f"Asked question: {str(query)}")
answer = ask(messages, str(query), model="claude-opus-4-8")
print(f"\nAnswer: {answer}")


# answer = ask(messages, question, model="claude-opus-4-8")
# print(f"Answer: {answer}")

