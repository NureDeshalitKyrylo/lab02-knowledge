"""Create repeatable scripted traces without Gemini API calls."""

import json
from pathlib import Path

from agent.loop import run_agent
from agent.state import AgentState


class ScriptedTools:
    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        if "глютен" in query.casefold():
            return ('<fragment source="[[Безглютенове харчування#Перехресний контакт і маркування]]" '
                    'path="04 Дієтичні обмеження/Безглютенове харчування.md" distance="0.11">'
                    'Перевіряй склад і перехресний контакт.</fragment>')
        if "варін" in query.casefold():
            return ('<fragment source="[[Варіння#Уточнення температури]]" '
                    'path="03 Способи приготування/Варіння.md" distance="0.10">'
                    'За звичайного тиску вода кипить приблизно при 100 °C.</fragment>')
        return ('<fragment source="[[Овочевий суп#Інгредієнти]]" '
                'path="02 Базові страви/Овочевий суп.md" distance="0.12">'
                'Картопля, морква, броколі та бульйон.</fragment>')

    def read_note(self, path: str) -> str:
        if "Безглютенове" in path:
            return '<note source="[[Безглютенове харчування]]">Перевір склад продуктів і ризик перехресного контакту.</note>'
        if "Варіння" in path:
            return '<note source="[[Варіння]]">Точка кипіння залежить від тиску та висоти.</note>'
        return '<note source="[[Овочевий суп]]">Приготуй овочі у бульйоні до м’якості.</note>'


def save(name: str, state: AgentState) -> None:
    folder = Path(__file__).resolve().parent / "traces"
    folder.mkdir(exist_ok=True)
    data = {"mode": "scripted_offline", "goal": state.goal,
            "stop_reason": state.stop_reason, "steps": state.step,
            "llm_calls": state.llm_calls, "final_answer": state.final_answer,
            "trace": state.trace}
    (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    scenarios = [
        ("recipe_soup", "Створи овочевий суп", "овочевий суп інгредієнти",
         "02 Базові страви/Овочевий суп.md",
         "Звари картоплю, моркву й броколі в бульйоні до м’якості [[Овочевий суп#Інгредієнти]]."),
        ("diet_gluten", "Як адаптувати страву для безглютенового харчування?", "безглютенове глютен перехресний контакт",
         "04 Дієтичні обмеження/Безглютенове харчування.md",
         "Перевір склад кожного продукту та перехресний контакт [[Безглютенове харчування#Перехресний контакт і маркування]]."),
        ("method_boiling", "Як працює варіння?", "варіння точка кипіння",
         "03 Способи приготування/Варіння.md",
         "За звичайного тиску вода кипить приблизно при 100 °C [[Варіння#Уточнення температури]]."),
    ]
    for name, goal, query, path, answer in scenarios:
        actions = iter([
            {"action": "search_knowledge", "arguments": {"query": query}},
            {"action": "read_note", "arguments": {"path": path}},
            {"action": "finish", "arguments": {"answer": answer}},
        ])
        save(name, run_agent(goal, decide=lambda *a, queue=actions: next(queue),
                             tools=ScriptedTools(), verbose=False))


if __name__ == "__main__":
    main()
