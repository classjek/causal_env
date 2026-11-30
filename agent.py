"""LiteLLM-driven agent loop. Only imports experiment, per the one-directional import rule."""
import json
import time

import litellm
from dotenv import load_dotenv

from experiment import Environment, Episode

load_dotenv()  # reads .env into the environment so litellm can find the provider API key

_RATE_LIMIT_RETRIES = 8
_RATE_LIMIT_BACKOFF_S = 2.0  # Doubleword's 429 body includes a retry-after of ~1s; this is deliberately a bit more conservative


def _complete_with_rate_limit_retry(**kwargs):
    """litellm.completion, retrying on a 429 (e.g. Doubleword's per-model in-flight-request
    cap) instead of letting it kill the whole run -- needed once multiple episodes run
    concurrently and can collectively exceed that cap, even though each one only ever has
    one request in flight at a time on its own."""
    for attempt in range(_RATE_LIMIT_RETRIES):
        try:
            return litellm.completion(**kwargs)
        except litellm.RateLimitError:
            if attempt == _RATE_LIMIT_RETRIES - 1:
                raise
            time.sleep(_RATE_LIMIT_BACKOFF_S)

def _system_prompt(env: Environment, min_steps: int = 0) -> str:
    n = env.config.n
    k = env.config.k
    intervenable = [i for i in range(n) if env.intervenable[i]]
    prompt = f"""You are exploring a hidden system of {n} variables, indexed 0 to {n - 1}. Each variable holds a real number, always kept within [-{k}, {k}]. Your goal: figure out the causal relationships between them.

Each variable's new value is its old value plus a sum of terms, each a constant times one or two other variables multiplied together.

You can directly set the value of these variables: {intervenable}. Each step, choose any subset of them and set each to any real number you like (values outside [-{k}, {k}] are clipped to that range) -- but at least one variable overall must be left unset each step. Any variable you don't set this step, including an intervenable one you chose not to touch, still evolves on its own according to a hidden rule -- it is not guaranteed to stay the same just because you left it alone.

The world is stateful — your actions accumulate and there's no reset. Plan accordingly.

You have a limited number of steps; remaining count is shown each turn. Use them deliberately."""

    if min_steps > 0:
        prompt += f" You must take at least {min_steps} actions before you are allowed to stop experimenting; after that, you may stop at any point before your budget runs out."
    else:
        prompt += " You are encouraged to use your entire budget, though you may stop experimenting at any point before it runs out."

    prompt += """

When you're done, you will be asked a series of questions based on Pearl's Causal Hierarchy, covering observation, intervention, and counterfactual reasoning."""

    if not env.config.drift:
        prompt += "\n\nIf you ever set every variable you can set to 0 at the same time, the state will stay exactly the same for as long as you keep leaving those variables at 0 -- it starts changing again as soon as you set any of them away from 0."

    return prompt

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
_MAX_FLOOR_NUDGES = 5  # bounded retries for a stop attempt below min_steps; none of these consume budget either


def _build_tool(env: Environment) -> dict:
    intervenable = [i for i in range(env.config.n) if env.intervenable[i]]
    k = env.config.k
    return {
        "type": "function",
        "function": {
            "name": "act",
            "description": "Set any subset of the intervenable variables for the next step. Pass an empty list to intervene on nothing this step.",
            "parameters": {
                "type": "object",
                "properties": {
                    "interventions": {
                        "type": "array",
                        "maxItems": env.config.n - 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "variable": {"type": "integer", "enum": intervenable},
                                "value": {"type": "number", "minimum": -k, "maximum": k},
                            },
                            "required": ["variable", "value"],
                        },
                        "description": "Zero or more (variable, value) pairs to force this step. "
                                        "At least one variable must be left unforced each step.",
                    },
                },
                "required": ["interventions"],
            },
        },
    }


def _initial_observation(episode: Episode) -> str:
    return f"Remaining actions: {episode.budget}\nCurrent state: {[float(v) for v in episode.state]}"


def _result_observation(episode: Episode) -> str:
    remaining = episode.budget - episode.steps_used
    return f"New state: {[float(v) for v in episode.state]}\nRemaining actions: {remaining}"


def _parse_interventions(raw, intervenable: set[int], n: int) -> dict[int, float]:
    if not isinstance(raw, list):
        raise ValueError("interventions must be a list of {variable, value} objects")
    result: dict[int, float] = {}
    for item in raw:
        if not isinstance(item, dict) or "variable" not in item or "value" not in item:
            raise ValueError("each intervention must have a 'variable' and a 'value'")
        variable = item["variable"]
        if variable not in intervenable:
            raise ValueError(f"variable {variable} is not intervenable")
        result[int(variable)] = float(item["value"])
    if len(result) >= n:
        raise ValueError(f"cannot intervene on all {n} variables in the same step -- at least one must be left to evolve on its own")
    return result


def run_episode(
    env: Environment, budget: int, model: str = "claude-opus-4-8",
    api_base: str | None = None, api_key: str | None = None, min_steps: int = 0,
) -> tuple[Episode, list[dict]]:
    """Drive one episode to completion (or early stop) by calling `model` through LiteLLM.
    Returns the finished episode and the full message transcript (so `ask` can continue it).
    api_base/api_key are passed through to litellm for non-default providers (e.g. any
    OpenAI-compatible host); left as None, litellm falls back to its normal env-var lookup.
    min_steps is a disclosed rule (same tier as the budget itself, not a strategy hint): a
    stop attempt before reaching it is refused and the model is told to keep going."""
    episode = Episode(env, budget)
    intervenable = {i for i in range(env.config.n) if env.intervenable[i]}
    tool = _build_tool(env)
    messages = [
        {"role": "system", "content": _system_prompt(env, min_steps)},
        {"role": "user", "content": _initial_observation(episode)},
    ]
    completion_kwargs = {}
    if api_base is not None:
        completion_kwargs["api_base"] = api_base
    if api_key is not None:
        completion_kwargs["api_key"] = api_key

    floor_nudges = 0
    while episode.steps_used < episode.budget:
        for _ in range(_MAX_RETRIES):
            response = _complete_with_rate_limit_retry(model=model, messages=messages, tools=[tool], **completion_kwargs)
            message = response.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                if episode.steps_used < min_steps:
                    floor_nudges += 1
                    if floor_nudges > _MAX_FLOOR_NUDGES:
                        raise RuntimeError(
                            f"model would not continue past {episode.steps_used} steps "
                            f"despite a minimum of {min_steps}"
                        )
                    messages.append(message.model_dump())
                    messages.append({
                        "role": "user",
                        "content": (
                            f"You've taken {episode.steps_used} action(s) so far, but you must take at "
                            f"least {min_steps} before you may stop experimenting. Call `act` again."
                        ),
                    })
                    break
                return episode, messages  # agent chose to stop experimenting early

            call = calls[0]
            try:
                args = json.loads(call.function.arguments)
                interventions = _parse_interventions(args.get("interventions"), intervenable, env.config.n)
            except ValueError as e:
                messages.append(message.model_dump())
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": f"Error: {e}. Call `act` again with the correct format.",
                })
                continue

            episode.act(interventions)
            messages.append(message.model_dump())
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": _result_observation(episode),
            })
            break
        else:
            raise RuntimeError("model repeatedly returned malformed tool calls")

    return episode, messages


def ask(messages: list[dict], question: str, model: str = "claude-opus-4-8") -> str:
    """Continue the episode's own conversation to ask a causal question — the model
    answers with the full real transcript as context, not a self-written summary."""
    messages = messages + [{"role": "user", "content": question}]
    response = litellm.completion(model=model, messages=messages)
    return response.choices[0].message.content


def _build_answer_tool(kind: str, k: float | None = None) -> dict:
    if kind == "numeric":
        if k is None:
            raise ValueError("k (the clip bound) is required for kind='numeric'")
        properties = {
            "value": {
                "type": "number",
                "minimum": -k,
                "maximum": k,
                "description": f"Your numeric answer. Must be within [-{k}, {k}] -- every variable's value is always clipped to that range.",
            }
        }
        required = ["value"]
    elif kind == "boolean":
        properties = {"affects": {"type": "boolean", "description": "True for yes, false for no."}}
        required = ["affects"]
    else:
        raise ValueError(f"unknown answer kind: {kind}")

    return {
        "type": "function",
        "function": {
            "name": "answer",
            "description": "Submit your answer to the question.",
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def ask_structured(
    messages: list[dict], question: str, kind: str, model: str = "claude-opus-4-8", k: float | None = None,
    api_base: str | None = None, api_key: str | None = None,
) -> tuple[float | bool, str | None]:
    """Like ask, but forces the model to submit its answer through a typed tool call
    instead of prose, so the result is a clean float (kind='numeric') or bool
    (kind='boolean') with no text parsing. Does not mutate the passed-in messages list.
    k (the clip bound) is required for kind='numeric', so the tool schema can remind the
    model its answer must fall within [-k, k]. api_base/api_key are passed through to
    litellm for non-default providers, same as run_episode. Returns (answer, reasoning) --
    reasoning is the model's reasoning_content for this answer call if the provider exposes
    one (e.g. DeepSeek), else None (e.g. Claude doesn't populate this field)."""
    convo = messages + [{"role": "user", "content": question}]
    tool = _build_answer_tool(kind, k)
    completion_kwargs = {}
    if api_base is not None:
        completion_kwargs["api_base"] = api_base
    if api_key is not None:
        completion_kwargs["api_key"] = api_key

    for _ in range(_MAX_RETRIES):
        response = _complete_with_rate_limit_retry(
            model=model, messages=convo, tools=[tool],
            tool_choice={"type": "function", "function": {"name": "answer"}},
            **completion_kwargs,
        )
        message = response.choices[0].message
        calls = message.tool_calls or []
        if not calls:
            convo.append(message.model_dump())
            convo.append({"role": "user", "content": "Please submit your answer using the `answer` tool."})
            continue

        call = calls[0]
        try:
            args = json.loads(call.function.arguments)
            reasoning = getattr(message, "reasoning_content", None)
            if kind == "numeric":
                return float(args["value"]), reasoning
            affects = args["affects"]
            if not isinstance(affects, bool):
                raise TypeError(f"'affects' must be a boolean, got {affects!r}")
            return affects, reasoning
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
            convo.append(message.model_dump())
            convo.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": f"Error: {e}. Call `answer` again with the correct format.",
            })

    raise RuntimeError("model repeatedly failed to submit a valid structured answer")
