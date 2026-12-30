"""Одиничний виклик моделі для порівняння з агентом."""

from agent.reasoning import MODEL, get_client


def one_shot_answer(goal: str) -> str:
    """Повертає відповідь Gemini без інструментів."""
    response = get_client().models.generate_content(model=MODEL, contents=goal)
    return response.text or ""
