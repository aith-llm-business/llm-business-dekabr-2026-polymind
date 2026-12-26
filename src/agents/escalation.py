"""EscalationAgent (раздел 10): узел с одним LLM-вызовом. Собирает пакет
для оператора по строгой схеме и записывает его в таблицу escalations
кодом, а не инструментом модели.

client_notice из того же вызова уходит клиенту напрямую, композер в
передаче не участвует. Если эскалация случилась после волн, код добавляет
к уведомлению client_points из отчётов RESOLVED и PARTIAL, чтобы клиент не
потерял готовые ответы. Суммы и даты приходят только оттуда: если они есть
в самом client_notice, код заменяет его шаблонным текстом.
"""

import re
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agents.config import ROLE_ESCALATION, load_config
from agents.llm import structured_runner
from agents.plan import latest_reports
from agents.runtime import get_store, log_llm_call, logger
from agents.schemas import EscalationPackage
from agents.state import TicketState

PROMPT_PATH = Path(__file__).parent / "prompts" / "escalation.md"

# Суммы и даты в уведомлении запрещены: цифры с ₽/руб и даты вида 01.02
_AMOUNT_RE = re.compile(r"(\d[\d\s]*)\s*(?:₽|руб)")
_DATE_RE = re.compile(r"\d{1,2}[./]\d{1,2}")

TEMPLATE_NOTICE = (
    "Ваше обращение передано старшему оператору — он разберёт ситуацию и ответит вам."
    " Готовые ответы по уже решённым пунктам — ниже."
)


def sanitize_notice(notice: str) -> str:
    """Уведомление без сумм и дат: если они есть в тексте — код заменяет его
    шаблонным (раздел 10)."""
    if _AMOUNT_RE.search(notice) or _DATE_RE.search(notice):
        return TEMPLATE_NOTICE
    return notice


def append_resolved_points(state: TicketState, notice: str) -> str:
    """Готовые ответы из отчётов RESOLVED/PARTIAL добавляет код (раздел 10);
    суммы и даты приходят только оттуда."""
    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    done_points: list[str] = []
    for item_id, item in plan.items():
        if item.status not in ("RESOLVED", "PARTIAL"):
            continue
        report = actual.get(item_id)
        if report is None:
            continue
        done_points.extend(point.text for point in report.client_points)
    if not done_points:
        return notice
    return notice.rstrip(".") + ".\n\n" + "\n".join(f"— {point}" for point in done_points)


async def escalation(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Узел эскалации: пакет оператору + уведомление клиенту + запись в базу."""
    store = get_store()
    cfg = load_config()
    next_step = state.get("next_step")
    classification = state.get("classification")
    counters = state.get("counters")
    budget_spent = counters is not None and counters.ask_client_rounds >= cfg.budgets.ask_client_rounds
    reason = getattr(next_step, "escalation_reason", None) or (
        # Бюджет вопросов израсходован и код роутера сменил маршрут на ESCALATE
        "BUDGET_EXCEEDED"
        if (budget_spent and classification is not None and classification.route == "ESCALATE")
        else "ROUTER_DECISION"
        if (classification is not None and classification.route == "ESCALATE")
        else "SPECIALIST_FAILED"
    )
    urgency = classification.classification.urgency if classification else "MEDIUM"

    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    actions_done = []
    open_questions = []
    for item in plan.values():
        report = actual.get(item.id)
        if report is None:
            continue
        actions_done.extend(action for action in report.actions if action.status == "DONE")
        if report.clarification_question:
            open_questions.append(report.clarification_question)

    lines = [
        f"Причина передачи: {reason}. Срочность: {urgency}.",
        "Обращение клиента:",
        *(f"— {message.text}" for message in (state.get("client_messages") or [])[-3:]),
    ]
    if actions_done:
        lines.append("Выполнено системой:")
        for action in actions_done:
            lines.append(f"— {action.kind} {action.target_id} ({action.status})")
    if open_questions:
        lines.append("Открытые вопросы:")
        lines.extend(f"— {question}" for question in open_questions)

    started = time.monotonic()
    package: EscalationPackage | None = None
    raw: dict | None = None
    error: str | None = None
    try:
        runner = structured_runner(ROLE_ESCALATION, EscalationPackage, cfg, config)
        raw = await runner.ainvoke(
            {
                "messages": [
                    SystemMessage(content=PROMPT_PATH.read_text(encoding="utf-8")),
                    HumanMessage(content="\n".join(lines)),
                ]
            },
            config=config,
        )
        candidate = raw.get("parsed")
        if isinstance(candidate, EscalationPackage):
            package = candidate
        else:
            error = "выход эскалации не распознан"
    except Exception as exc:  # noqa: BLE001 — сбой узла не должен терять тикет
        error = str(exc)[:200]
        logger.warning("Эскалация: выход модели не получен (%s) — шаблонный пакет", exc)
    log_llm_call(
        state["ticket_id"],
        node="escalation",
        role=ROLE_ESCALATION,
        cfg=cfg,
        valid=package is not None,
        latency_ms=(time.monotonic() - started) * 1000,
        raw=raw.get("raw") if isinstance(raw, dict) and package is not None else None,
        error=error,
    )

    if package is None:
        package = EscalationPackage(
            summary="Передача после сбоя автоматической обработки. Контекст — в приложенных отчётах тикета.",
            actions_done=actions_done,
            open_questions=open_questions or ["Разобрать обращение вручную"],
            client_notice=TEMPLATE_NOTICE,
            reason=reason,  # type: ignore[arg-type]
            urgency=urgency,  # type: ignore[arg-type]
        )

    notice = sanitize_notice(package.client_notice)
    notice = append_resolved_points(state, notice)
    package = package.model_copy(update={"client_notice": notice})

    store.save_escalation(
        ticket_id=state["ticket_id"],
        package=package.model_dump(mode="json"),
        reason=reason,
        urgency=urgency,
    )
    return {"escalation": package, "status": "ESCALATED"}
