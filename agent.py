"""LiteLLM-driven agent loop. Only imports experiment, per the one-directional import rule."""
import json

import litellm
from dotenv import load_dotenv

from experiment import Environment, Episode

load_dotenv()  # reads .env into the environment so litellm can find the provider API key

SYSTEM_PROMPT = """You are exploring a hidden system of variables and levers. Turning levers on/off affects the variables in ways you don't yet know. Your goal: figure out the causal relationships between them.

The world is stateful — your actions accumulate and there's no reset. Plan accordingly.

Turning a lever off does not undo its past effects or restore any earlier values — it simply means that lever stops contributing to future changes from here.

You have a limited number of actions; remaining count is shown each step. Use them deliberately.

You won't see your full action history, only your own notes. Use the notes field to record what you learn, or it's lost.

When done, you'll be asked causal questions about the system."""

# make formal query language and give that in instruction
# implement little language -> look at Haskell for examples
# try without notes 

# write down latex version of decisions made
# show to Alvaro, see what he thinks 

# what is a reasonable query 
# when dos it depend on some information about the agent (epistemic state?)
# to what extent does it rely on the agent's world model
#   embedded agency, intrinsic motivation


# giving test in advance -> no longer need oracle 
# maybe give it queries beforehand. Maybe do something if it is able to exactly simulate that question
#  does this change for counterfactuals 
# maybe give it query language + hints, like (state) + (1,0,0)
#   A procedure that they know they will be tested on 

_MAX_RETRIES = 3  # bounded retries for a malformed tool call within one step; none of these consume budget


def _build_tool(q: int) -> dict:
    return {
        "type": "function",
        "function": {
            "name": "act",
            "description": "Set the levers for the next step and record your notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "levers": {
                        "type": "array",
                        "items": {"type": "integer", "enum": [0, 1]},
                        "minItems": q,
                        "maxItems": q,
                        "description": f"Exactly {q} values, one per lever (0 = off, 1 = on), in lever index order.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Your running notes: what you just learned and your plan. Replaces your previous notes entirely.",
                    },
                },
                "required": ["levers", "notes"],
            },
        },
    }


def _observation(episode: Episode) -> str:
    remaining = episode.budget - episode.steps_used
    return (
        f"Remaining actions: {remaining}\n"
        f"Current state: {list(episode.state)}\n"
        f"Your notes so far: {episode.notes or '(none yet)'}"
    )


def _parse_levers(raw, q: int) -> tuple[int, ...]:
    if not isinstance(raw, list) or len(raw) != q or any(v not in (0, 1) for v in raw):
        raise ValueError(f"levers must be a list of exactly {q} values, each 0 or 1")
    return tuple(raw)


def run_episode(env: Environment, budget: int, model: str = "claude-opus-4-8") -> Episode:
    """Drive one episode to completion (or early stop) by calling `model` through LiteLLM."""
    episode = Episode(env, budget)
    tool = _build_tool(env.config.q)

    while episode.steps_used < episode.budget:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _observation(episode)},
        ]
        for _ in range(_MAX_RETRIES):
            response = litellm.completion(model=model, messages=messages, tools=[tool])
            message = response.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                return episode  # agent chose to stop experimenting early

            call = calls[0]
            args = json.loads(call.function.arguments)
            try:
                levers = _parse_levers(args.get("levers"), env.config.q)
            except ValueError as e:
                messages.append(message.model_dump())
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": f"Error: {e}. Call `act` again with the correct format.",
                })
                continue

            episode.notes = args.get("notes", "")
            episode.act(levers)
            break
        else:
            raise RuntimeError("model repeatedly returned malformed tool calls")

    return episode


def ask(episode: Episode, question: str, model: str = "claude-opus-4-8") -> str:
    """Manual stand-in for the oracle: ask the model a causal question using the
    episode's own notes as context. No tools involved, just text in, text out."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Your notes from experimenting:\n{episode.notes}\n\nQuestion: {question}"},
    ]
    response = litellm.completion(model=model, messages=messages)
    return response.choices[0].message.content
