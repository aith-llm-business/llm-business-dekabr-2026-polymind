"""decision_gate: код без модели (раздел 7).

Выполняется, когда все ветки волны завершились, находит отчёты по пунктам
волны и вычисляет next_step; переход по нему делает условное ребро. Первая
волна — тоже его работа: ребро роутера EXECUTE_PLAN всегда ведёт сюда, и
первый заход происходит с пустыми отчётами — узел только формирует волну
по плану.

Проверка до правил: если денежный контур вернул операции AWAITING_APPROVAL,
следующий шаг всегда composer в режиме WAITING_APPROVAL и пауза. Дальше
правила применяются сверху вниз: срабатывает первое подходящее.
"""

from langchain_core.runnables import RunnableConfig
from langgraph.types import Send

from agents.config import load_config
from agents.plan import (
    INTENT_PARTS,
    has_money_wave,
    latest_reports,
    money_part_pending,
    pending_specialist_wave,
)
from agents.schemas import Counters, NextStep, PlanItem, SpecialistReport
from agents.state import TicketState

# Специалисты неденежной волны → узлы графа
_SPECIALIST_NODES = {
    "ORDERS": "orders_agent",
    "PRODUCT_EXPERT": "product_expert_agent",
}


def _classify_report(report: SpecialistReport | None) -> str:
    """Классификация отчёта пункта для правил 1–3. Отсутствие отчёта —
    отдельная категория «missing»: это правило 2 («включая отсутствие
    отчёта»), не уточнение."""
    if report is None:
        return "missing"
    if report.status == "NEEDS_CLARIFICATION":
        return "clarify"
    if report.status == "FAILED" and report.failure_kind == "NOT_FOUND":
        return "clarify"
    if report.status == "ESCALATE":
        return "escalate"
    if report.status == "FAILED":
        return "escalate"
    if report.status == "MISROUTED":
        return "misrouted"
    return "done"


def apply_report_statuses(plan: dict[str, PlanItem], reports: list[SpecialistReport]) -> dict[str, PlanItem]:
    """Переносит статусы отчётов волны в статусы пунктов плана.

    MISROUTED здесь не переносится: им занимается правило 3. Пункт без
    отчёта помечается FAILED — правило 2 трактует это как «сбой, включая
    отсутствие отчёта».
    """
    actual = latest_reports(reports)
    updated: dict[str, PlanItem] = {}
    for item_id, item in plan.items():
        item = item.model_copy()
        if item.status == "IN_PROGRESS":
            report = actual.get(item_id)
            kind = _classify_report(report)
            if kind == "done":
                item.status = report.status  # type: ignore[assignment]
            elif kind == "clarify":
                item.status = "NEEDS_CLARIFICATION"
            elif kind == "escalate":
                item.status = "ESCALATED"  # специалист просит человека
            elif kind == "missing":
                item.status = "FAILED"  # сбой, включая отсутствие отчёта
            elif kind == "misrouted":
                pass  # статус не меняется до правила 3
        updated[item_id] = item
    return updated


def has_awaiting_approval(plan: dict[str, PlanItem], reports: list[SpecialistReport]) -> bool:
    """Проверка до правил: у денежного контура есть операции AWAITING_APPROVAL."""
    actual = latest_reports(reports)
    for item_id, item in plan.items():
        if not item.money:
            continue
        report = actual.get(item_id)
        if report is not None and any(action.status == "AWAITING_APPROVAL" for action in report.actions):
            return True
    return False


def decide(state: TicketState) -> dict:
    """Чистое ядро decision_gate: правила раздела 7 → обновлённый план,
    next_step и счётчики. Отделено от узла для юнит-тестов."""
    cfg = load_config()
    plan = dict(state.get("plan") or {})
    reports = state.get("reports") or []
    counters = state.get("counters") or Counters()
    counters = counters.model_copy()
    wave_index = state.get("wave_index", 0)

    # Пункты текущего круга — те, что были IN_PROGRESS до переноса статусов
    # отчётов в план: после переноса их статусы уже терминальные.
    in_flight_ids = {item.id for item in plan.values() if item.status == "IN_PROGRESS"}
    plan = apply_report_statuses(plan, reports)
    actual = latest_reports(reports)

    # Пункты денежной волны этого захода: у них неденежный статус уже
    # терминальный (основание готовил ORDERS), но сбой биллинга обязан дойти
    # до правил, иначе денежная волна перезапускается бесконечно.
    for item in plan.values():
        if item.wave == wave_index and money_part_pending(item, actual.get(item.id)):
            in_flight_ids.add(item.id)
    in_flight = [plan[item_id] for item_id in sorted(in_flight_ids)]

    def step(action: str, mode: str | None, reason: str, **extra: object) -> dict:
        next_step = NextStep(action=action, mode=mode, reason=reason, **extra)  # type: ignore[arg-type]
        return {
            "plan": plan,
            "next_step": next_step,
            "counters": counters,
            "wave_index": wave_index,
        }

    kinds = {item.id: _classify_report(actual.get(item.id)) for item in in_flight}

    # BillingAgent отчитался по пункту: денежная часть закрыта, даже если
    # операций он не предложил, — иначе волна повторялась бы до recursion_limit.
    previous = state.get("next_step")
    if previous is not None and previous.action == "billing":
        for item in in_flight:
            if item.money and kinds[item.id] == "done":
                item.money_settled = True

    # Проверка до правил (раздел 7): сверхлимитные операции → composer
    # WAITING_APPROVAL; вопрос клиенту или эскалация по соседнему пункту
    # увели бы поток раньше, чем money_pause записал заявку.
    if has_awaiting_approval(plan, reports):
        return step("composer", "WAITING_APPROVAL", "денежный контур ждёт подтверждения оператора")

    # Правило 1: нужна информация от клиента (NEEDS_CLARIFICATION или
    # FAILED с NOT_FOUND); не более 2 раундов вопросов на тикет вместе
    # с вопросами роутера, дальше — эскалация.
    if any(kind == "clarify" for kind in kinds.values()):
        if counters.ask_client_rounds < cfg.budgets.ask_client_rounds:
            counters.ask_client_rounds += 1
            result = step("composer", "QUESTION", "специалист просит уточнение у клиента")
            result["status"] = "WAITING_CLIENT"
            return result
        for item in in_flight:
            if kinds.get(item.id) == "clarify":
                plan[item.id] = item.model_copy(update={"status": "ESCALATED"})
        return step(
            "escalation",
            None,
            "исчерпан бюджет раундов вопросов",
            escalation_reason="BUDGET_EXCEEDED",
        )

    # Правило 2: нужен человек — ESCALATE, FAILED с POLICY_FORBIDDEN, сбой
    # после внутреннего повтора (TOOL_ERROR/OTHER, включая отсутствие
    # отчёта), исчерпан бюджет, второй MISROUTED на том же пункте.
    human_items = [item for item in in_flight if kinds.get(item.id) in ("escalate", "missing")]
    if human_items:
        reason = "SPECIALIST_FAILED"
        for item in human_items:
            report = actual.get(item.id)
            if report is not None and report.failure_kind == "POLICY_FORBIDDEN":
                reason = "POLICY_FORBIDDEN"
        for item in human_items:
            plan[item.id] = item.model_copy(update={"status": "ESCALATED"})
        return step(
            "escalation",
            None,
            f"сбой специалиста по пунктам {[item.id for item in human_items]}",
            escalation_reason=reason,
        )

    # Правило 3: MISROUTED с suggested_intent, перенаправлений у пункта ещё
    # не было — код меняет интент пункта по статической таблице и запускает
    # пункт нужному специалисту следующей волной. Второй промах (или промах
    # без подсказки) — эскалация.
    misrouted = [item for item in in_flight if kinds.get(item.id) == "misrouted"]
    if misrouted:
        item = misrouted[0]
        report = actual.get(item.id)
        suggested = report.suggested_intent if report is not None else None
        # OTHER специалиста не имеет: такой пункт отдаём человеку
        if item.reroutes == 0 and suggested is not None and suggested.intent != "OTHER":
            item.reroutes += 1
            item.source = "reroute"
            item.intent = suggested
            specialist, money = INTENT_PARTS[suggested.intent]
            item.specialist = specialist
            item.money = money
            wave_index += 1
            item.status = "IN_PROGRESS"
            item.wave = wave_index
            # Чисто денежный интент готовит сразу BillingAgent
            action = "wave" if specialist else "billing"
            return step(action, None, f"перенаправление {item.id} по MISROUTED")
        plan[item.id] = item.model_copy(update={"status": "ESCALATED"})
        return step(
            "escalation",
            None,
            f"второй MISROUTED по пункту {item.id}",
            escalation_reason="SPECIALIST_FAILED",
        )

    # Правило 4: дальше по плану — неденежные пункты, затем деньги, затем FINAL.
    fan = pending_specialist_wave(plan)
    if fan:
        wave_index += 1
        for items in fan.values():
            for item in items:
                item.status = "IN_PROGRESS"
                item.wave = wave_index
        return step(
            "wave",
            None,
            "неденежная волна: " + ", ".join(sorted(fan)),
        )

    if has_money_wave(plan, reports):
        wave_index += 1
        for item in plan.values():
            if money_part_pending(item, actual.get(item.id)):
                item.wave = wave_index
                if item.status == "PENDING":
                    item.status = "IN_PROGRESS"
        return step("billing", None, "денежная волна: подготовка операций BillingAgent")

    return step("composer", "FINAL", "план исчерпан")


async def decision_gate(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Узел decision_gate: применяет правила и возвращает обновления состояния."""
    return decide(state)


def route_after_decision_gate(state: TicketState) -> list[Send] | str:
    """Условное ребро после decision_gate: веер Send по специалистам,
    денежная волна, композер или эскалация (разделы 2 и 5).

    Веер считается по пунктам, только что запущенным в текущую волну
    (IN_PROGRESS с wave == wave_index): decision_gate пометил их перед
    ребром. По одному Send на специалиста (раздел 5).
    """
    next_step = state.get("next_step")
    if next_step is None:
        return "composer"
    if next_step.action == "wave":
        wave = state.get("wave_index", 0)
        fan: dict[str, list[PlanItem]] = {}
        for item in (state.get("plan") or {}).values():
            if item.status == "IN_PROGRESS" and item.wave == wave and item.specialist:
                fan.setdefault(item.specialist, []).append(item)
        sends = []
        for specialist in fan:
            node = _SPECIALIST_NODES.get(specialist)
            if node is None:
                continue
            # Send передаёт специалисту полный снимок состояния: срез задания
            # обёртка вычислит из плана (пункты IN_PROGRESS своей волны).
            sends.append(Send(node, dict(state)))
        if sends:
            return sends
        return "composer"
    if next_step.action == "billing":
        return "billing_agent"
    if next_step.action == "escalation":
        return "escalation"
    return "composer"
