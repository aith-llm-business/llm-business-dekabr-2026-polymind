"""Сборка моделей по ролям из config/models.yaml (раздел 14).

Имя модели на "stub-" включает заглушку (src/agents/llm_stubs.py): сценарий
прогона приходит через configurable["stub_scenario"] и доходит до любого узла
графа. Остальные имена — реальный путь через API, совместимый с OpenAI
(ChatOpenAI + with_structured_output + with_retry + with_fallbacks).

Фолбэк (раздел 4): повтор тем же промптом (with_retry) → другая модель того
же класса (with_fallbacks); без самописных циклов.
"""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from agents.config import ROLE_ROUTER, AppConfig, ModelSpec, llm_api_credentials
from agents.llm_stubs import StubScenario

STUB_SCENARIO_KEY = "stub_scenario"
STUB_ROLE_KEY = "stub_role_key"

# Повторы вызова модели сверх первого (раздел 15): classify — 1 и 2 повтора,
# composer — 1 и 1 повтор; остальные роли — 1 повтор.
MODEL_RETRIES: dict[str, int] = {
    ROLE_ROUTER: 2,
}


def get_stub_scenario(config: dict[str, Any] | None) -> StubScenario | None:
    """Сценарий заглушек из configurable (кладёт движок запуска)."""
    if not config:
        return None
    configurable = config.get("configurable") or {}
    scenario = configurable.get(STUB_SCENARIO_KEY)
    return scenario if isinstance(scenario, StubScenario) else None


def get_stub_role_key(role: str, config: dict[str, Any] | None) -> str:
    """Ключ очереди заглушки: роль, а для специалистов — «роль:имя».

    Параллельные специалисты (веер Send) делят одну роль specialist, но
    должны получать свои очереди ответов — иначе расход сценариев
    недетерминирован. Обёртка специалиста кладёт своё имя в
    configurable[STUB_ROLE_KEY].
    """
    if not config:
        return role
    configurable = config.get("configurable") or {}
    return str(configurable.get(STUB_ROLE_KEY) or role)


def build_chat_model(role: str, cfg: AppConfig, config: dict[str, Any] | None = None) -> BaseChatModel:
    """Роль → модель. Заглушки требуют пер-сценарный StubScenario."""
    spec = cfg.model_spec(role)
    if spec.model.startswith("stub-"):
        scenario = get_stub_scenario(config)
        if scenario is None:
            raise RuntimeError(
                f"Роль {role} настроена на заглушку {spec.model!r}, но сценария прогона нет:"
                f" передайте StubScenario в configurable['{STUB_SCENARIO_KEY}']"
            )
        key = get_stub_role_key(role, config)
        return scenario.build_model(key, model_name=spec.model)
    return _build_openai_model(spec)


def _build_openai_model(spec: ModelSpec) -> ChatOpenAI:
    """Реальный путь: API, совместимый с OpenAI; ключ и URL — из .env."""
    api_key, base_url = llm_api_credentials()
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "temperature": 0,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if spec.reasoning_effort is not None:
        kwargs["reasoning_effort"] = spec.reasoning_effort
    return ChatOpenAI(**kwargs)


def structured_runner(
    role: str,
    schema: type[BaseModel],
    cfg: AppConfig,
    config: dict[str, Any] | None,
    validator: RunnableLambda | None = None,
) -> Runnable:
    """Один валидируемый контракт для узлов с одним LLM-вызовом.

    Цепочка: with_structured_output(include_raw=True) → семантическая
    валидация (если есть) → with_retry → with_fallbacks. Возвращает dict
    {"raw": AIMessage, "parsed": instance} — токены берутся из raw.
    """

    def _chain(model: BaseChatModel) -> Runnable:
        # function_calling, а не строгий json_schema: в схемах есть свободный
        # словарь entities, строгий режим таких полей не допускает
        chain: Runnable = model.with_structured_output(schema, method="function_calling", include_raw=True)
        if validator is not None:
            chain = chain | validator
        return chain

    primary = _chain(build_chat_model(role, cfg, config))
    attempts = 1 + MODEL_RETRIES.get(role, 1)
    chain: Runnable = primary.with_retry(stop_after_attempt=attempts)
    spec = cfg.model_spec(role)
    if spec.fallback:
        fallback_spec = ModelSpec(model=spec.fallback)
        if spec.fallback.startswith("stub-"):
            scenario = get_stub_scenario(config)
            if scenario is not None:
                key = get_stub_role_key(role, config)
                fallback_model = scenario.build_model(key, model_name=spec.fallback)
                chain = chain.with_fallbacks([_chain(fallback_model)])
        else:
            chain = chain.with_fallbacks([_chain(_build_openai_model(fallback_spec))])
    return chain
