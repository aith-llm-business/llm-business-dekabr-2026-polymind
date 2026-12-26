"""Загрузка config/models.yaml: распределение моделей, политика, бюджеты.

Раздел 14: распределение моделей — конфиг «роль → модель», не код. Ключ и
базовый URL — в .env (LLM_API_KEY, LLM_BASE_URL), в конфиге их нет.
"""

import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from tools.policy import PolicyLimits

# Имена ролей (раздел 14; операторы — раздел 12)
ROLE_ROUTER = "router_classify"
ROLE_SPECIALIST = "specialist"
ROLE_COMPOSER = "composer"
ROLE_CURATOR = "curator"
ROLE_ESCALATION = "escalation"
ROLE_JUDGE = "judge"
ROLE_EMBEDDING = "embedding"
# Операторы (раздел 12): базовая роль оператора и старший оператор —
# подтверждения сверхлимитных операций. Старшему назначается более сильная
# модель, чем базовой роли.
ROLE_OPERATOR = "operator"
ROLE_OPERATOR_SENIOR = "operator_senior"


@dataclass
class ModelSpec:
    """Одна роль: модель, фолбэк, усилие рассуждения."""

    model: str
    fallback: str | None = None
    reasoning_effort: int | str | None = None


@dataclass
class Budgets:
    """Бюджеты и предохранители (раздел 15)."""

    specialist_model_calls: int = 6
    specialist_retries: int = 1
    ask_client_rounds: int = 2
    recursion_limit: int = 120


@dataclass
class Limits:
    """Пределы одновременных запросов (раздел 12, правило 5); применяются
    при живых моделях, на заглушках не используются."""

    llm_concurrency: int = 10
    qdrant_concurrency: int = 10


@dataclass
class AppConfig:
    models: dict[str, ModelSpec] = field(default_factory=dict)
    policy: PolicyLimits = field(default_factory=PolicyLimits)
    budgets: Budgets = field(default_factory=Budgets)
    limits: Limits = field(default_factory=Limits)

    def model_spec(self, role: str) -> ModelSpec:
        if role not in self.models:
            raise KeyError(f"В config/models.yaml нет роли {role!r}")
        return self.models[role]


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "models.yaml"


def load_config(path: str | Path | None = None) -> AppConfig:
    """Читает config/models.yaml; отсутствие файла — ошибка конфигурации."""
    file_path = Path(path) if path else _default_config_path()
    raw: dict[str, Any] = yaml.safe_load(file_path.read_text(encoding="utf-8"))

    models: dict[str, ModelSpec] = {}
    for role, spec in raw.get("models", {}).items():
        models[role] = ModelSpec(
            model=spec.get("model", ""),
            fallback=spec.get("fallback"),
            reasoning_effort=spec.get("reasoning_effort"),
        )

    policy_raw = raw.get("policy", {})
    policy = PolicyLimits(
        refund_first_line_limit=Decimal(str(policy_raw.get("refund_first_line_limit", 3000))),
        approval_claim_minutes=int(policy_raw.get("approval_claim_minutes", 15)),
    )

    budgets_raw = raw.get("budgets", {})
    budgets = Budgets(
        specialist_model_calls=int(budgets_raw.get("specialist_model_calls", 6)),
        specialist_retries=int(budgets_raw.get("specialist_retries", 1)),
        ask_client_rounds=int(budgets_raw.get("ask_client_rounds", 2)),
        recursion_limit=int(budgets_raw.get("recursion_limit", 120)),
    )
    limits_raw = raw.get("limits", {})
    limits = Limits(
        llm_concurrency=int(limits_raw.get("llm_concurrency", 10)),
        qdrant_concurrency=int(limits_raw.get("qdrant_concurrency", 10)),
    )
    return AppConfig(models=models, policy=policy, budgets=budgets, limits=limits)


def llm_api_credentials() -> tuple[str | None, str | None]:
    """Ключ и базовый URL из окружения (.env); в коде и конфиге их нет."""
    return os.getenv("LLM_API_KEY"), os.getenv("LLM_BASE_URL")
