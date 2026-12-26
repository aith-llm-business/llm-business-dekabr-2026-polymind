"""MemoryCurator (раздел 11): узел с одним LLM-вызовом и записью.

Запускается, когда тикет приходит в RESOLVED или ESCALATED. Дешёвая модель
извлекает типизированные факты; source_ticket_id добавляет код — модель его
не передаёт. Ничего, кроме фактов, не пишется. Запись — в Qdrant
(customer_facts и resolved_tickets), сбой записи не влияет на исход тикета.
"""

import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agents.config import ROLE_CURATOR, load_config
from agents.llm import structured_runner
from agents.plan import latest_reports
from agents.runtime import log_llm_call, logger
from agents.schemas import CuratedFact, CuratorOutput
from agents.state import TicketState

PROMPT_PATH = Path(__file__).parent / "prompts" / "curator.md"


def ticket_digest(state: TicketState) -> str:
    """Сводка тикета для куратора: тексты клиента и факты из отчётов."""
    lines = ["Обращение клиента:"]
    lines.extend(f"— {message.text}" for message in (state.get("client_messages") or [])[-3:])
    actual = latest_reports(state.get("reports") or [])
    points = []
    for report in actual.values():
        points.extend(point.text for point in report.client_points)
    if points:
        lines.append("Итоги обработки:")
        lines.extend(f"— {point}" for point in points)
    response = (state.get("responses") or [None])[-1]
    if response is not None:
        lines.append(f"Исход: {state.get('status')}")
    return "\n".join(lines)


async def curator(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Узел куратора: факты в долгосрочную память (раздел 11)."""
    cfg = load_config()
    facts: list[CuratedFact] = []
    raw: dict | None = None
    error: str | None = None
    started = time.monotonic()
    try:
        runner = structured_runner(ROLE_CURATOR, CuratorOutput, cfg, config)
        raw = await runner.ainvoke(
            {
                "messages": [
                    SystemMessage(content=PROMPT_PATH.read_text(encoding="utf-8")),
                    HumanMessage(content=ticket_digest(state)),
                ]
            },
            config=config,
        )
        parsed = raw.get("parsed")
        if isinstance(parsed, CuratorOutput):
            facts = parsed.facts
        else:
            error = "выход куратора не распознан"
    except Exception as exc:  # noqa: BLE001 — куратор не влияет на исход тикета
        error = str(exc)[:200]
        logger.warning("Куратор: выход модели не получен (%s)", exc)
    log_llm_call(
        state["ticket_id"],
        node="curator",
        role=ROLE_CURATOR,
        cfg=cfg,
        valid=error is None,
        latency_ms=(time.monotonic() - started) * 1000,
        raw=raw.get("raw") if isinstance(raw, dict) and error is None else None,
        error=error,
    )

    ticket_id = state["ticket_id"]
    customer_id = state["customer_id"]
    typed = [fact.model_copy() for fact in facts]

    from memory.qdrant_memory import MemoryClient

    memory = MemoryClient()
    # source_ticket_id у каждого факта обязателен (раздел 11) —
    # добавляет код при записи, модель его не передаёт.
    memory.save_facts(customer_id, ticket_id, typed)
    summary_lines = [message.text for message in (state.get("client_messages") or [])]
    memory.save_ticket_summary(
        customer_id,
        ticket_id,
        summary=" | ".join(summary_lines)[:500] or ticket_id,
        intents=[item.intent.intent for item in (state.get("plan") or {}).values()],
        outcome=str(state.get("status")),
    )
    return {}
