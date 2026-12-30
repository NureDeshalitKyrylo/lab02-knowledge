# Лабораторна робота № 2

Окремий репозиторій для продовження агента зі створення рецептів із ЛР № 1.
Проєкт `kb-agent` індексує Markdown-нотатки Obsidian у Chroma та надає агенту
дії `search_knowledge` і `read_note`.

## Склад

- `kb-agent/` — Python-проєкт, індексатор, пошук, агент і тести.
- `../kb-vault/` — сховище Obsidian. За замовчуванням шлях задається через
  `VAULT_PATH=../../kb-vault` у `.env` проєкту.

## Підготовка у WSL

```bash
cd "/mnt/c/Users/kiril/OneDrive/Документы/ChatGPT/Skills usage/lab02-knowledge/kb-agent"
cp .env.example .env
# Відредагуйте VAULT_PATH, якщо сховище розташоване в іншому місці.
uv sync
uv run pytest -q
uv run python -m kb.indexer
uv run python main.py "Створи овочевий суп із бази знань на 2 порції"
```

У `.env` вкажіть наявний Gemini API key і шлях до Windows-сховища, доступний
із WSL. Стандартне значення `../../kb-vault` уже вказує на папку поруч із
репозиторієм, якщо структура каталогів збережена.
Не комітьте `.env`, `chroma_data/` або `traces/`.

