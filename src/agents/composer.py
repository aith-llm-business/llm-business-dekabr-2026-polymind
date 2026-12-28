"""ResponseComposer (раздел 9): один LLM-вызов, не агент. Читает отчёты,
классификацию и режим из next_step; пишет ComposedResponse. Судьбу тикета
не решает.

Проверка ответа — кодом, без модели: покрытие пунктов RESOLVED/PARTIAL и
OTHER, суммы и даты только из client_points, WITHDRAWN без секции, вопрос
в режиме QUESTION. Провал → один повтор с замечаниями → шаблонный ответ из
client_points, собранный кодом. Клиент всегда получает ответ.
"""

import re
import time
from decimal import Decimal
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agents.config import ROLE_COMPOSER, load_config
from agents.llm import structured_runner
from agents.plan import latest_reports
from agents.runtime import LlmCallRecorder, log_llm_call, logger, with_recorder
from agents.schemas import (
    ClassifyOutput,
    ComposedResponse,
    NextStep,
    ResponseSection,
)
from agents.state import TicketState

PROMPT_PATH = Path(__file__).parent / "prompts" / "composer.md"

# Число с разбивкой на тысячи (пробел или неразрывный пробел) и копейками
_NUMBER = r"(?<!\d)((?:\d{1,3}(?:\s\d{3})+|\d+)(?:[.,]\d{1,2})?)"
_NUMBER_RE = re.compile(_NUMBER + r"(?!\d)")
_AMOUNT_RE = re.compile(_NUMBER + r"\s*(?:₽|руб)")
# Дата вида 05.12 или 05.12.2026, но не сумма с копейками
_DATE_RE = re.compile(r"(?<!\d)\d{1,2}[./]\d{1,2}(?:\.\d{2,4})?(?!\d|\s*(?:₽|руб))")
# Обещания сроков и условий: если фраза не из client_points, у пункта должна
# быть опора на правила базы знаний (policy_refs), иначе это обещание вне политики
_PROMISE_RE = re.compile(r"(рабоч\w*\s+дн\w*|календарн\w*\s+дн\w*|в течение \w+|до \d+ \w+)", re.IGNORECASE)


def _validate_response(state: TicketState, response: ComposedResponse) -> list[str]:
    """Детерминированная проверка текста клиенту (раздел 9). Возвращает
    список замечаний; пустой — ответ принят."""
    plan = state.get("plan") or {}
    classification: ClassifyOutput | None = state.get("classification")
    actual = latest_reports(state.get("reports") or [])
    mode = response.mode
    remarks: list[str] = []

    covered = {section.plan_item_id for section in response.sections}
    must_cover = [
        item_id for item_id, item in plan.items() if item.status in ("RESOLVED", "PARTIAL") and item.money is not None
    ]
    # WAITING_APPROVAL: пункты с операциями в ожидании ещё не закрыты — их
    # секции обязательны только для RESOLVED/PARTIAL.
    for item_id in must_cover:
        if item_id not in covered:
            remarks.append(f"нет секции по пункту {item_id} ({plan[item_id].status})")

    has_other = classification is not None and any(
        intent.intent == "OTHER" for intent in classification.classification.intents
    )
    if has_other and None not in covered:
        remarks.append("в классификации есть OTHER — нужна секция «вне компетенции» без plan_item_id")

    # WITHDRAWN без секции, кроме случаев исполненных действий
    for item_id, item in plan.items():
        if item.status == "WITHDRAWN" and item_id in covered:
            report = actual.get(item_id)
            actions_done = report is not None and any(a.status == "DONE" for a in report.actions)
            if not actions_done:
                remarks.append(f"пункт {item_id} WITHDRAWN не должен иметь секции")

    # Суммы и даты — только из client_points пункта
    for section in response.sections:
        if section.plan_item_id is None:
            continue
        report = actual.get(section.plan_item_id)
        known_texts = " ".join(point.text for point in report.client_points) if report else ""
        for match in _AMOUNT_RE.finditer(section.text):
            amount = _parse_amount(match.group(1))
            if _amount_known(known_texts, amount):
                continue
            remarks.append(f"сумма {match.group(0)!r} в секции {section.plan_item_id} не из client_points")
        for match in _DATE_RE.finditer(section.text):
            if match.group(0) in known_texts:
                continue
            remarks.append(f"дата {match.group(0)!r} в секции {section.plan_item_id} не из client_points")
        # Нет обещаний вне политики: сверка с policy_refs (раздел 9)
        report_for_item = actual.get(section.plan_item_id)
        has_policy_refs = bool(report_for_item and report_for_item.policy_refs)
        for match in _PROMISE_RE.finditer(section.text):
            phrase = match.group(0)
            if phrase.lower() in known_texts.lower() or has_policy_refs:
                continue
            remarks.append(
                f"обещание срока/условия {phrase!r} в секции {section.plan_item_id}"
                " не из client_points и без policy_refs"
            )

    # Вступление, концовка и секция «вне компетенции»: сумма должна быть хотя
    # бы в одном отчёте
    all_facts = " ".join(point.text for report in actual.values() for point in report.client_points)
    free_text = [response.intro, response.outro, *(s.text for s in response.sections if s.plan_item_id is None)]
    for match in _AMOUNT_RE.finditer("\n".join(free_text)):
        if not _amount_known(all_facts, _parse_amount(match.group(1))):
            remarks.append(f"сумма {match.group(0)!r} вне секций пунктов не из client_points")

    # QUESTION: вопросы специалистов должны дойти до клиента
    if mode == "QUESTION":
        questions = [report.clarification_question for report in actual.values() if report.clarification_question]
        joined = " ".join(section.text for section in response.sections) + response.intro
        for question in questions:
            if question and question not in joined:
                remarks.append(f"вопрос специалиста не вошёл в ответ: {question[:40]}…")
    return remarks


def _parse_amount(text: str) -> Decimal:
    return Decimal(re.sub(r"\s", "", text).replace(",", "."))


def _amount_known(text: str, amount: Decimal) -> bool:
    """Проверяет, что сумма встречается в тексте фактов — с ₽ или без."""
    return any(_parse_amount(match.group(1)) == amount for match in _NUMBER_RE.finditer(text))


def _build_prompt(state: TicketState, mode: str, remarks: list[str]) -> list:
    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    lines = [f"Режим ответа: {mode}."]
    if remarks:
        lines.append("Предыдущая попытка не прошла проверку. Замечания:")
        lines.extend(f"— {remark}" for remark in remarks)
    lines.append("")
    lines.append("Пункты плана и отчёты:")
    for item_id, item in plan.items():
        report = actual.get(item_id)
        lines.append(
            f"[{item_id}] интент {item.intent.intent}, статус {item.status}"
            + (f", вопросы: {report.clarification_question}" if report and report.clarification_question else "")
        )
        if report:
            for point in report.client_points:
                lines.append(f"  факт: {point.text}")
            if report.policy_refs:
                lines.append(f"  правила базы знаний: {', '.join(report.policy_refs)}")
    classification = state.get("classification")
    if classification is not None:
        other = [intent.brief for intent in classification.classification.intents if intent.intent == "OTHER"]
        if other:
            lines.append(f"Темы вне компетенции (нужна секция без plan_item_id): {'; '.join(other)}")
    return [
        SystemMessage(content=PROMPT_PATH.read_text(encoding="utf-8")),
        HumanMessage(content="\n".join(lines)),
    ]


def template_response(state: TicketState, mode: str) -> ComposedResponse:
    """Шаблонный ответ из client_points — клиент всегда получает ответ
    (раздел 9)."""
    plan = state.get("plan") or {}
    actual = latest_reports(state.get("reports") or [])
    classification = state.get("classification")
    sections: list[ResponseSection] = []
    for item_id, item in plan.items():
        report = actual.get(item_id)
        if item.status in ("RESOLVED", "PARTIAL") and report is not None:
            text = "; ".join(point.text for point in report.client_points) or "Пункт обработан."
            sections.append(ResponseSection(plan_item_id=item_id, text=text))
    if classification is not None and any(intent.intent == "OTHER" for intent in classification.classification.intents):
        sections.append(ResponseSection(plan_item_id=None, text="Эта тема вне компетенции первой линии поддержки."))
    intros = {
        "FINAL": "Готовим ответ по вашему обращению.",
        "QUESTION": "Чтобы продолжить, нам нужно немного уточнить детали.",
        "WAITING_APPROVAL": ("Часть операций ждёт подтверждения старшего оператора, обычно в течение рабочего дня."),
    }
    return ComposedResponse(mode=mode, intro=intros[mode], sections=sections, outro="Спасибо за обращение в «Витрину».")  # type: ignore[arg-type]


async def composer(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Узел композера: один LLM-вызов + проверка кодом + один повтор +
    шаблонный ответ. Токены и задержка — в ticket_outcomes движка (раздел 16)."""
    next_step: NextStep | None = state.get("next_step")
    mode = (next_step.mode if next_step else "FINAL") or "FINAL"
    cfg = load_config()

    async def attempt(remarks: list[str]) -> ComposedResponse | None:
        started = time.monotonic()
        recorder = LlmCallRecorder()
        parsed: ComposedResponse | None = None
        error: str | None = "выход композера не распознан"
        try:
            runner = structured_runner(ROLE_COMPOSER, ComposedResponse, cfg, config)
            raw = await runner.ainvoke(_build_prompt(state, mode, remarks), config=with_recorder(config, recorder))
            if isinstance(raw.get("parsed"), ComposedResponse):
                parsed, error = raw["parsed"], None
        except Exception as exc:  # noqa: BLE001 — повтор по разделу 9
            logger.warning("Композер: попытка не удалась: %s", exc)
            error = str(exc)[:200]
        log_llm_call(
            state["ticket_id"],
            node="composer",
            role=ROLE_COMPOSER,
            cfg=cfg,
            valid=parsed is not None,
            latency_ms=(time.monotonic() - started) * 1000,
            recorder=recorder,
            error=error,
        )
        return parsed

    response = await attempt([])
    remarks = _validate_response(state, response) if response is not None else ["выход композера не распознан"]
    if remarks:
        response2 = await attempt(remarks)
        if response2 is not None:
            response = response2
            remarks = _validate_response(state, response)
    if response is None or remarks:
        if remarks:
            logger.warning("Композер: проверка не пройдена (%s) — шаблонный ответ", remarks)
        response = template_response(state, mode)

    updates: dict = {"responses": [response]}
    if mode == "WAITING_APPROVAL":
        updates["status"] = "WAITING_APPROVAL"
    if mode == "FINAL":
        updates["status"] = "RESOLVED"
    return updates


def route_after_composer(state: TicketState) -> str:
    """Условное ребро композера (раздел 2): FINAL → куратор, QUESTION →
    конец (клиент отвечает новым запуском), WAITING_APPROVAL → money_pause."""
    response = (state.get("responses") or [None])[-1]
    mode = (
        response.mode if response is not None else (state.get("next_step").mode if state.get("next_step") else "FINAL")
    )
    if mode == "WAITING_APPROVAL":
        return "money_pause"
    if mode == "QUESTION":
        return "__end__"
    return "curator"
