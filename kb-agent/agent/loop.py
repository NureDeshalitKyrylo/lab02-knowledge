"""Цикл Observe → Reason → Validate → Act → Evaluate."""

import time
from collections.abc import Callable

from .errors import DecisionError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision

MAX_STEPS = 6
MAX_LLM_CALLS = 6
MAX_ACTIONS = 6
DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools=None) -> str | None:
    """Execute a validated knowledge-base action."""
    action, args = decision["action"], decision["arguments"]
    if action == "finish":
        if not any(item.get("action") == "search_knowledge" for item in state.trace):
            raise DecisionError("finish requires a knowledge-base search first")
        state.final_answer = args["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None
    if tools is None:
        from kb.tools import build_tools
        tools = build_tools()
    if action == "search_knowledge":
        return tools.search_knowledge(args["query"], args.get("tag"))
    if action == "read_note":
        return tools.read_note(args["path"])
    raise DecisionError(f"no handler for action {action!r}")


def run_agent(
    goal: str,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
    max_llm_calls: int = MAX_LLM_CALLS,
    max_actions: int = MAX_ACTIONS,
    verbose: bool = True,
    tools=None,
) -> AgentState:
    """Виконує цикл із незалежними обмеженнями кроків, викликів і дій."""
    if min(max_steps, max_llm_calls, max_actions) < 1:
        raise ValueError("Усі ліміти мають бути додатними.")
    state = AgentState(goal=goal)
    actions = 0
    while not state.finished:
        reason = (
            "max_steps" if state.step >= max_steps else
            "max_llm_calls" if state.llm_calls >= max_llm_calls else
            "max_actions" if actions >= max_actions else None
        )
        if reason:
            state.finished = True
            state.stop_reason = reason
            state.final_answer = f"Агент зупинився через ліміт {reason}."
            break
        state.step += 1
        started = time.perf_counter()
        record = {"step": state.step}
        decision = None
        try:
            state.llm_calls += 1
            decision = decide(goal, state.observations.copy(), state.step, max_steps)
            validate_decision(decision)
            observation = execute_action(decision, state, tools)
            actions += 1
            record.update(action=decision["action"], arguments=decision["arguments"],
                          decision_summary=decision.get("decision_summary", ""))
        except DecisionError as exc:
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None, decision_summary="")
        except Exception as exc:
            # Повідомлення SDK можуть містити чутливі дані.
            observation = f"ERROR: виклик моделі не виконано ({type(exc).__name__})."
            record.update(action="api_error", arguments=None, decision_summary="")
            state.finished = True
            state.stop_reason = "api_error"
            state.final_answer = observation
        record.update(observation=observation, seconds=round(time.perf_counter() - started, 3))
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)
        if verbose:
            print(f"STEP {state.step}: {record['action']} {record['arguments'] or ''}")
            if observation is not None:
                print(f"  OBSERVATION: {observation}")
    return state
