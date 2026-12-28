# Хостовые цели через uv; контейнерные — через docker compose.
# Полный список: make help

COMPOSE := docker compose

# .env создаётся из .env.example (шаг 1 в README). Если файл есть, все uv-цели
# читают его значения (--env-file); если нет — работают на дефолтах кода,
# которые совпадают с .env.example.
ENV_FILE := $(if $(wildcard .env),--env-file .env,)

# Мультиагентной системе нужны langchain/langgraph (группа agents)
AGENTS_ENV_FILE := $(ENV_FILE)

.PHONY: help
help:
	@echo "make install        — создать venv и поставить зависимости (uv, включая dev)"
	@echo "make up             — поднять qdrant и embedder"
	@echo "make index          — полная переиндексация базы знаний в qdrant"
	@echo "make search QUERY=… — поиск по базе знаний с хоста (CLI)"
	@echo "make tool-result QUERY=… — выдача в виде контекста для модели"
	@echo "make tool-schema    — перегенерировать src/retrieval/tool_schema.json"
	@echo "make list-chunks    — список фрагментов базы знаний"
	@echo "make eval           — метрики поиска на хосте (нужен eval/retrieval/run_eval.py)"
	@echo "make eval-docker    — метрики поиска в контейнере (профиль eval)"
	@echo "make synth          — регенерация синтетики data/synth с фиксированным seed"
	@echo "make demo SCENARIO=… — демо-сценарии мультиагентной системы на заглушках"
	@echo "make eval-agents    — прогон механики сценариев §21 и демо на заглушках"
	@echo "make economics-run  — прогон пайплайна чекпоинта 3 на моделях по API (нужен ключ в .env, платно)"
	@echo "make economics      — квантили, стоимость, сервер и график по журналу (без API)"
	@echo "make memory-prune KEEP=20 — очистка долгосрочной памяти (не более N фактов на клиента)"
	@echo "make logs / ps      — логи и статус compose-сервисов"
	@echo "make down           — остановить сервисы"
	@echo "make test / lint    — pytest / ruff"

.PHONY: install
install:
	uv sync --extra dev --extra agents

.PHONY: up
up:
	$(COMPOSE) up -d --build qdrant embedder
	@echo "Qdrant: http://localhost:6333/dashboard, embedder: http://localhost:8100/health"

.PHONY: index
index:
	$(COMPOSE) --profile indexing run --rm --build indexer

.PHONY: search
ifdef QUERY
search:
	uv run $(ENV_FILE) python -m retrieval.cli search "$(QUERY)"
else
search:
	@echo "Использование: make search QUERY=\"как вернуть товар\"" && exit 1
endif

.PHONY: tool-result
ifdef QUERY
tool-result:
	uv run $(ENV_FILE) python -m retrieval.cli tool-result "$(QUERY)"
else
tool-result:
	@echo "Использование: make tool-result QUERY=\"как вернуть товар\"" && exit 1
endif

.PHONY: tool-schema
tool-schema:
	uv run $(ENV_FILE) python -m retrieval.cli tool-schema --write

.PHONY: list-chunks
list-chunks:
	uv run $(ENV_FILE) python -m retrieval.cli list-chunks

.PHONY: eval
eval:
	uv run $(ENV_FILE) python eval/retrieval/run_eval.py

.PHONY: eval-docker
eval-docker:
	$(COMPOSE) --profile eval run --rm --build eval

.PHONY: logs
logs:
	$(COMPOSE) logs -f --tail 100

.PHONY: ps
ps:
	$(COMPOSE) ps

.PHONY: down
down:
	$(COMPOSE) down

.PHONY: test
test:
	uv run $(ENV_FILE) pytest

.PHONY: lint
lint:
	uv run ruff check .
	uv run ruff format --check .

# ---------- Мультиагентная система (чекпоинт 3) ----------

.PHONY: synth
synth:
	uv run $(ENV_FILE) python data/synth/generate.py

.PHONY: demo
ifdef SCENARIO
demo:
	uv run $(ENV_FILE) python -m demo.cli run "$(SCENARIO)"
else
demo:
	uv run $(ENV_FILE) python -m demo.cli list
endif

.PHONY: eval-agents
eval-agents:
	uv run $(ENV_FILE) python eval/agents/run_scenarios.py

.PHONY: memory-prune
ifdef KEEP
memory-prune:
	uv run $(ENV_FILE) python -m memory.prune --keep $(KEEP)
else
memory-prune:
	uv run $(ENV_FILE) python -m memory.prune
endif

# ---------- Экономика пайплайна (чекпоинт 3) ----------

.PHONY: economics-run
economics-run:
	uv run $(ENV_FILE) python eval/economics/run_pipeline.py

.PHONY: economics
economics:
	uv run --with matplotlib python eval/economics/analyze.py
