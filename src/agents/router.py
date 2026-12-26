"""TicketRouter: классификация и маршрут — ровно один LLM-вызов за вход
(раздел 4). Это не агент: инструменты и внутреннего цикла нет, вся
сложность — в коде узла.

Режим один — классификация: classification пуста или пришло новое сообщение
клиента. Маршрут ASK_CLIENT уходит клиенту напрямую из выхода классификации
(мимо композера); код узла ведёт счётчик раундов вопросов: если два раунда
на тикет уже израсходованы, маршрут меняется на ESCALATE. Слияние плана —
правила раздела 4, выполняет код (plan.merge_plan).
"""

import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from agents.config import ROLE_ROUTER, load_config
from agents.llm import structured_runner
from agents.plan import build_plan, latest_reports, merge_plan
from agents.runtime import get_store, log_llm_call, logger, message_tokens
from agents.schemas import Classification, ClassifyOutput, Counters, IntentItem
from agents.state import TicketState

PROMPT_PATH = Path(__file__).parent / "prompts" / "router_classify.md"


def validate_classify_output(raw: dict) -> dict:
    """Семантическая валидация выхода классификации (после синтаксической).

    Нарушение поднимает исключение — оно попадает в with_retry/with_fallbacks
    как обычная ошибка вызова (повтор тем же промптом → другая модель →
    ESCALATE), без самописных циклов.
    """
    parsed = raw.get("parsed")
    if not isinstance(parsed, ClassifyOutput):
        raise ValueError("Выход классификации не распознан по схеме")
    intents = parsed.classification.intents
    meaningful = [intent for intent in intents if intent.intent != "OTHER"]
    if parsed.route == "ASK_CLIENT" and not (parsed.question or "").strip():
        raise ValueError("Маршрут ASK_CLIENT требует непустой вопрос")
    if parsed.route == "EXECUTE_PLAN" and not meaningful:
        raise ValueError("EXECUTE_PLAN требует хотя бы один содержательный интент (не OTHER)")
    return raw


def _build_messages(state: TicketState, new_texts: list[str]) -> list:
    context = state.get("context")
    lines: list[str] = ["Обращение клиента:"]
    lines.extend(f"— {text}" for text in new_texts)
    if context is not None:
        facts = []
        if context.profile is not None:
            facts.append(f"клиент: {context.profile.full_name}")
        if context.recent_tickets:
            recent = "; ".join(
                f"{ticket.ticket_id}: {ticket.outcome} ({', '.join(ticket.intents) or 'без интентов'})"
                for ticket in context.recent_tickets
            )
            facts.append(f"последние обращения: {recent}")
        if context.memory_facts:
            facts.extend(f"факт памяти: {fact.text}" for fact in context.memory_facts[:5])
        if facts:
            lines.append("")
            lines.append("Контекст клиента:")
            lines.extend(f"— {fact}" for fact in facts)
    return [SystemMessage(content=PROMPT_PATH.read_text(encoding="utf-8")), HumanMessage(content="\n".join(lines))]


async def router(state: TicketState, config: RunnableConfig | None = None) -> dict:
    store = get_store()
    cfg = load_config()
    counters = state.get("counters") or Counters()
    messages = state.get("client_messages") or []
    new_messages = messages[counters.classified_messages :]

    if not new_messages and state.get("classification") is not None:
        # Классифицировать нечего: узел не должен вызываться в этом режиме.
        return {}

    new_texts = [message.text for message in new_messages]
    prompt_messages = _build_messages(state, new_texts)

    started = time.monotonic()
    valid = False
    output: ClassifyOutput | None = None
    input_tokens = output_tokens = None
    used_model = cfg.model_spec(ROLE_ROUTER).model
    try:
        runner = structured_runner(
            ROLE_ROUTER,
            ClassifyOutput,
            cfg,
            config,
            validator=RunnableLambda(validate_classify_output),
        )
        raw = await runner.ainvoke({"messages": prompt_messages}, config=config)
        candidate = raw["parsed"]
        if isinstance(candidate, ClassifyOutput):
            output = candidate
            valid = True
            input_tokens, output_tokens = message_tokens(raw.get("raw"))
    except Exception as exc:  # noqa: BLE001 — фолбэк маршрута по разделу 4
        logger.warning("Классификация не удалась (%s) — маршрут ESCALATE", exc)

    latency_ms = (time.monotonic() - started) * 1000
    # Сквозной журнал вызовов LLM (llm_calls, раздел 16): деталями события
    # остаётся router_calls — здесь фиксируются вызов, валидность и токены.
    log_llm_call(
        state["ticket_id"],
        node="router",
        role=ROLE_ROUTER,
        cfg=cfg,
        valid=valid,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        error=None if valid else "выход классификации не прошёл валидацию",
    )

    counters = counters.model_copy()
    counters.classified_messages += len(new_messages)

    if output is None:
        output = ClassifyOutput(
            classification=Classification(
                intents=[IntentItem(intent="OTHER", brief="обращение не удалось классифицировать")],
                urgency="MEDIUM",
                sentiment="NEUTRAL",
            ),
            route="ESCALATE",
            question=None,
            reason="Выход классификации не прошёл валидацию после повторов и фолбэка",
        )

    route = output.route
    status = state.get("status", "ACTIVE")
    if route == "ASK_CLIENT":
        budget = cfg.budgets.ask_client_rounds
        if counters.ask_client_rounds >= budget:
            # Бюджет вопросов исчерпан — код меняет маршрут на ESCALATE (раздел 4).
            route = "ESCALATE"
            output = output.model_copy(update={"route": "ESCALATE", "question": None})
            output.reason = f"{output.reason} (бюджет вопросов исчерпан — эскалация)"
        else:
            counters.ask_client_rounds += 1
            status = "WAITING_CLIENT"
    elif route == "EXECUTE_PLAN":
        status = "ACTIVE"

    classification = output
    plan = state.get("plan") or {}
    if plan:
        # Правилу «интент исчез, но действие уже выполнено» нужны отчёты:
        # без них исполненные пункты ошибочно помечались бы WITHDRAWN
        plan, _notes = merge_plan(plan, classification, latest_reports(state.get("reports") or []))
    else:
        plan = build_plan(classification)

    store.log_router_call(
        ticket_id=state["ticket_id"],
        model=used_model,
        route=route,
        output=classification.model_dump(mode="json"),
        valid=valid,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return {
        "classification": classification,
        "plan": plan,
        "counters": counters,
        "status": status,
    }


def route_after_router(state: TicketState) -> str:
    """Условное ребро роутера (раздел 2): EXECUTE_PLAN всегда ведёт в
    decision_gate — волну формирует он; ESCALATE — в эскалацию; ASK_CLIENT —
    конец запуска (клиент получил вопрос напрямую)."""
    classification = state.get("classification")
    if classification is None:
        return "escalation"
    if classification.route == "ESCALATE":
        return "escalation"
    if classification.route == "ASK_CLIENT":
        return "__end__"
    return "decision_gate"
