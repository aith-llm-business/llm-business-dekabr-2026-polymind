"""Обёртка специалистов (разделы 6 и 13): задание, вызов агента, отчёт.

Специалист — агент (модель, инструменты, цикл), собранный через create_agent
с response_format=ToolStrategy(SpecialistResult). Агент вызывается внутри узла-обёртки с
передачей родительского config, поэтому чекпойнтер один. В общее состояние
обёртка пишет только структурированные отчёты и собственную историю
сообщений. Отчёт — единственное, что специалист пишет в общее состояние.

Бюджеты (раздел 15): ModelCallLimitMiddleware(run_limit=6, exit_behavior="end")
— при исчерпании агент завершается без структурированного выхода, обёртка
получает отсутствие отчёта, а не исключение. Повтор сбоя — один, внутри
обёртки (decision_gate второго запуска не делает).
"""

import time
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolErrorMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from agents.config import ROLE_SPECIALIST, load_config
from agents.llm import STUB_ROLE_KEY, build_chat_model
from agents.plan import SPECIALIST_ACTION_KINDS, latest_reports, money_part_pending
from agents.runtime import LlmCallRecorder, get_store, log_llm_call, logger, with_recorder
from agents.schemas import PlanItem, SpecialistReport, SpecialistResult
from agents.state import TicketState
from tools.orders import SpecialistContext
from tools.policy import MONEY_KINDS

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"

# Имя специалиста → ключ его истории сообщений в состоянии тикета
MESSAGE_KEYS = {
    "ORDERS": "orders_messages",
    "BILLING": "billing_messages",
    "PRODUCT_EXPERT": "product_expert_messages",
}

_SPECIALIST_NODES = {
    "ORDERS": "orders_agent",
    "BILLING": "billing_agent",
    "PRODUCT_EXPERT": "product_expert_agent",
}


class ToolAuditMiddleware(AgentMiddleware):
    """Общая обёртка вокруг вызова инструмента — одна на все инструменты
    (раздел 13): проверяет, что вызов исполняется с контекстом специалиста
    (владелец и тикет), и журналирует вызовы. Сам фильтр по владельцу —
    внутри инструментов, в SQL (раздел 6: «в коде, не в промпте»); обёртка
    гарантирует, что инструмент не исполнится вовсе, если контекста нет.
    """

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        self._audit(request)
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self._audit(request)
        return await handler(request)

    @staticmethod
    def _audit(request: Any) -> None:
        runtime = getattr(request, "runtime", None)
        context = getattr(runtime, "context", None)
        if not isinstance(context, SpecialistContext):
            raise RuntimeError("Инструмент вызван без контекста специалиста: customer_id/ticket_id не установлены")
        logger.debug("tool_call %s (ticket=%s)", request.tool_call.get("name"), context.ticket_id)


def _tool_error_handler(exc: Exception, request: Any) -> str:
    """Сбой инструмента возвращается модели как ToolMessage со статусом
    error (раздел 13, ToolErrorMiddleware); специалист сообщит об этом в
    отчёте FAILED с failure_kind=TOOL_ERROR."""
    name = request.tool_call["name"]
    return (
        f"Инструмент `{name}` завершился ошибкой ({type(exc).__name__}); проверь вход и повтори или верни отчёт FAILED."
    )


# Критичный middleware первым (раздел 13): обёртки вкладываются, первый
# охватывает остальные; аудит инструментов — сразу после лимита вызовов
_TOOL_MIDDLEWARE_AFTER_LIMIT = (
    ToolAuditMiddleware(),
    ToolRetryMiddleware(max_retries=1, on_failure="continue"),
    ToolErrorMiddleware(_tool_error_handler),
)


def build_specialist_agent(tools: list, system_prompt: str, config: RunnableConfig | None):
    """Собирает агента специалиста: модель роли specialist, инструменты,
    строгий отчёт по схеме, бюджеты (разделы 6, 13, 15)."""
    cfg = load_config()
    model = build_chat_model(ROLE_SPECIALIST, cfg, config)
    return create_agent(
        model,
        tools=list(tools),
        system_prompt=system_prompt,
        response_format=ToolStrategy(SpecialistResult),
        middleware=[
            ModelCallLimitMiddleware(run_limit=cfg.budgets.specialist_model_calls, exit_behavior="end"),
            *_TOOL_MIDDLEWARE_AFTER_LIMIT,
        ],
        context_schema=SpecialistContext,
    )


def build_task_text(name: str, assignments: list[PlanItem], state: TicketState) -> str:
    """Задание специалисту: только его срез — пункты, сущности, контекст
    клиента, отчёты предыдущих волн как основания (раздел 5)."""
    lines = [f"Задание по пунктам плана ({len(assignments)}):"]
    for item in assignments:
        lines.append("")
        lines.append(f"Пункт {item.id}, интент {item.intent.intent}:")
        lines.append(f"— что спрашивает клиент: {item.intent.brief}")
        if item.intent.entities:
            entities = "; ".join(f"{key}={value}" for key, value in item.intent.entities.items())
            lines.append(f"— сущности: {entities}")
        if item.money and name == "BILLING":
            lines.append("— у пункта есть денежная часть: предложи операции со статусом PROPOSED")

    reports = state.get("reports") or []
    grounds: dict[str, list[str]] = {}
    for report in reports:
        points = [point.text for point in report.client_points]
        if points:
            grounds.setdefault(report.plan_item_id, []).extend(points)
    if grounds:
        lines.append("")
        lines.append("Основания из отчётов предыдущих волн:")
        for item_id, points in grounds.items():
            lines.append(f"— {item_id}: " + " | ".join(points[:5]))

    context = state.get("context")
    if context is not None:
        lines.append("")
        if context.profile is not None:
            lines.append(f"Клиент: {context.profile.full_name}")
        if context.memory_facts:
            facts = "; ".join(fact.text for fact in context.memory_facts[:3])
            lines.append(f"Факты из прошлых обращений: {facts}")

    messages = state.get("client_messages") or []
    if messages:
        lines.append("")
        lines.append("Тексты клиента:")
        lines.extend(f"— {message.text}" for message in messages[-3:])
    return "\n".join(lines)


def failed_report(item: PlanItem, *, failure_kind: str = "OTHER") -> SpecialistReport:
    """Детерминированный отчёт FAILED, когда структурированного выхода нет
    (раздел 6): обёртка формирует его сама, без модели."""
    return SpecialistReport(
        plan_item_id=item.id,
        status="FAILED",
        failure_kind=failure_kind,  # type: ignore[arg-type]
        clarification_question=None,
        suggested_intent=None,
        new_intent=None,
        actions=[],
        client_points=[],
        policy_refs=[],
    )


def _normalize_actions(report: SpecialistReport, name: str) -> SpecialistReport:
    """Статусы денежных операций ставит только денежный контур: что бы ни
    написала модель, у BILLING это предложение, а у остальных таких операций нет."""
    actions = []
    for action in report.actions:
        if action.kind in MONEY_KINDS:
            if name == "BILLING":
                actions.append(action.model_copy(update={"status": "PROPOSED"}))
        elif name == "BILLING" and action.kind not in SPECIALIST_ACTION_KINDS:
            logger.warning("BILLING: неизвестный вид операции %r — пункт уходит человеку", action.kind)
            return report.model_copy(update={"status": "FAILED", "failure_kind": "OTHER", "actions": []})
        else:
            actions.append(action)
    return report.model_copy(update={"actions": actions})


def with_previous_report(report: SpecialistReport, previous: SpecialistReport | None) -> SpecialistReport:
    """Отчёт BILLING становится актуальным для пункта: переносим в него факты
    и действия неденежной части, иначе клиент и оператор их не увидят."""
    if previous is None:
        return report
    known = {point.text for point in report.client_points}
    return report.model_copy(
        update={
            "client_points": [p for p in previous.client_points if p.text not in known] + report.client_points,
            "policy_refs": list(dict.fromkeys(previous.policy_refs + report.policy_refs)),
            "actions": [a for a in previous.actions if a.kind in SPECIALIST_ACTION_KINDS] + report.actions,
        }
    )


def normalize_reports(
    result: SpecialistResult, assignments: list[PlanItem], name: str = "BILLING"
) -> list[SpecialistReport]:
    """Приводит отчёты агента к пунктам задания: по пункту без отчёта —
    FAILED (OTHER); FAILED с NEEDS_INFO нормализуется в NEEDS_CLARIFICATION
    (специалист просит данные — это уточнение по правилу 1 раздела 7)."""
    by_item: dict[str, SpecialistReport] = {}
    for report in result.reports:
        by_item[report.plan_item_id] = report

    reports: list[SpecialistReport] = []
    for item in assignments:
        report = by_item.get(item.id)
        if report is None:
            reports.append(failed_report(item))
            continue
        report = _normalize_actions(report.model_copy(update={"plan_item_id": item.id}), name)
        if report.status == "FAILED" and report.failure_kind == "NEEDS_INFO":
            question = report.clarification_question or "Уточните, пожалуйста, детали вашего обращения"
            report = report.model_copy(update={"status": "NEEDS_CLARIFICATION", "clarification_question": question})
        reports.append(report)
    return reports


async def run_specialist(
    *,
    name: str,
    tools: list,
    prompt_file: str,
    state: TicketState,
    config: RunnableConfig | None,
) -> dict:
    """Узел-обёртка специалиста: задание → агент → отчёты + история сообщений.

    Срез задания (раздел 5): ORDERS и PRODUCT_EXPERT берут свои пункты
    неденежной волны (IN_PROGRESS той же волны); BILLING готовит операции по
    ВСЕМ пунктам с незакрытой денежной частью денежной волны — у таких
    пунктов поле specialist указывает готовителя основания (ORDERS или
    пусто), а не биллинг.
    """
    plan = state.get("plan") or {}
    wave = state.get("wave_index", 0)
    if name == "BILLING":
        actual_reports = latest_reports(state.get("reports") or [])
        assignments = [
            item
            for item in plan.values()
            if item.money and item.wave == wave and money_part_pending(item, actual_reports.get(item.id))
        ]
    else:
        assignments = [
            item
            for item in plan.values()
            if item.specialist == name and item.status == "IN_PROGRESS" and item.wave == wave
        ]
    if not assignments:
        return {}

    store = get_store()
    cfg = load_config()
    task_text = build_task_text(name, assignments, state)
    # Сценарий заглушек размечается по имени специалиста (параллельные ветки
    # делят одну роль): ключ в configurable, конфиг не мутируем.
    specialist_config = {
        **(config or {}),
        "configurable": {
            **((config or {}).get("configurable") or {}),
            STUB_ROLE_KEY: f"specialist:{name}",
        },
    }
    agent = build_specialist_agent(tools, (PROMPTS_DIR / prompt_file).read_text(encoding="utf-8"), specialist_config)
    context = SpecialistContext(customer_id=state["customer_id"], ticket_id=state["ticket_id"])

    started = time.monotonic()
    recorder = LlmCallRecorder()
    structured: SpecialistResult | None = None
    messages: list[AnyMessage] = []
    last_error: Exception | None = None
    attempts = 1 + max(cfg.budgets.specialist_retries, 0)
    for _ in range(attempts):
        try:
            result = await agent.ainvoke(
                {"messages": [HumanMessage(content=task_text)]},
                config=with_recorder(specialist_config, recorder),
                context=context,
            )
            messages = list(result.get("messages") or [])
            candidate = result.get("structured_response")
            if isinstance(candidate, SpecialistResult):
                structured = candidate
                break
        except Exception as exc:  # noqa: BLE001 — повтор внутри обёртки, раздел 7
            last_error = exc
            logger.warning("Специалист %s упал (попытка повторяется): %s", name, exc)

    latency_ms = (time.monotonic() - started) * 1000
    if structured is None:
        if last_error is not None:
            logger.warning("Специалист %s: отчёта нет после повтора — %s", name, last_error)
        reports = [failed_report(item) for item in assignments]
    else:
        reports = normalize_reports(structured, assignments, name)
    if name == "BILLING":
        reports = [with_previous_report(report, actual_reports.get(report.plan_item_id)) for report in reports]

    # Сквозной журнал llm_calls (раздел 16): строка на каждый вызов модели в
    # агентном цикле, включая попытку, которая закончилась сбоем.
    log_llm_call(
        state["ticket_id"],
        node=f"specialist:{name}",
        role=ROLE_SPECIALIST,
        cfg=cfg,
        valid=structured is not None,
        latency_ms=latency_ms,
        recorder=recorder,
        agent_loop=True,
        error=None if structured is not None else "структурированный отчёт не получен",
    )

    for report in reports:
        store.log_specialist_report(
            ticket_id=state["ticket_id"],
            specialist=name,
            report=report.model_dump(mode="json"),
            latency_ms=latency_ms / max(len(reports), 1),
        )
    message_key = MESSAGE_KEYS[name]
    return {"reports": reports, message_key: messages}
