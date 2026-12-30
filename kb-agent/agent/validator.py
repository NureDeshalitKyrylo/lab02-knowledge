"""Strict allowlist and argument validation for agent decisions."""

from .errors import DecisionError

ALLOWED_ACTIONS = {
    "search_knowledge": {"required": {"query"}, "optional": {"tag"}},
    "read_note": {"required": {"path"}, "optional": set()},
    "finish": {"required": {"answer"}, "optional": set()},
}


def validate_decision(decision: dict) -> None:
    if not isinstance(decision, dict):
        raise DecisionError("decision must be an object")
    action = decision.get("action")
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise DecisionError(f"unknown action: {action!r}")
    arguments = decision.get("arguments")
    if not isinstance(arguments, dict):
        raise DecisionError("arguments must be a JSON object")
    spec = ALLOWED_ACTIONS[action]
    if missing := spec["required"] - arguments.keys():
        raise DecisionError(f"missing arguments for {action}: {sorted(missing)}")
    if extra := arguments.keys() - spec["required"] - spec["optional"]:
        raise DecisionError(f"unexpected arguments for {action}: {sorted(extra)}")
    for key, value in arguments.items():
        if value is None and key in spec["optional"]:
            continue
        if not isinstance(value, str) or not value.strip():
            raise DecisionError(f"argument {key!r} must be a non-empty string")
    if "decision_summary" in decision and not isinstance(decision["decision_summary"], str):
        raise DecisionError("decision_summary must be a string")
