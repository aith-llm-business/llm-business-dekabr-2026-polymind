"""План тикета и волны (раздел 5): статическая таблица «интент → части»,
сборка и слияние плана (правила раздела 4), признаки готовности волн.

Жизненный цикл плана ведёт код: строит router по классификации, статусы и
волны выставляет decision_gate. Порядок интентов в классификации ни на что
не влияет.
"""

from agents.schemas import ClassifyOutput, Intent, IntentItem, PlanItem, SpecialistName, SpecialistReport
from tools.policy import MONEY_KINDS

# Статическая таблица «интент → части пункта» (раздел 5).
# specialist — кто готовит основание неденежной части; money — есть ли
# денежная часть (исполняет денежный контур, раздел 8).
INTENT_PARTS: dict[Intent, tuple[SpecialistName | None, bool]] = {
    "ORDER_STATUS": ("ORDERS", False),
    "DELIVERY_ISSUE": ("ORDERS", True),
    "ORDER_CANCEL": ("ORDERS", True),
    "ORDER_RETURN": ("ORDERS", True),
    "PAYMENT_REFUND": (None, True),
    "SUBSCRIPTION_MANAGE": (None, True),
    "PRODUCT_QUESTION": ("PRODUCT_EXPERT", False),
    "POLICY_QUESTION": ("PRODUCT_EXPERT", False),
    "OTHER": (None, False),  # пункта плана нет — композер отвечает «вне компетенции»
}

# Действия specialists вне денег: фиксация статуса, претензия, отмена заказа.
# Они не мешают признаку «денежная часть не исполнена».
SPECIALIST_ACTION_KINDS = {"REGISTER_CLAIM", "CANCEL_ORDER"}

# Действие исполнено; денежная часть пункта считается закрытой, когда все
# денежные действия последнего отчёта в терминальных статусах.
_SETTLED_ACTION_STATUSES = {"DONE", "SKIPPED", "REJECTED_BY_OPERATOR"}

# Пункт отозван клиентом или уже передан человеку: деньги по нему не готовим
_NO_MONEY_ITEM_STATUSES = {"WITHDRAWN", "ESCALATED", "FAILED"}


def make_plan_item(item_id: str, intent_item: IntentItem, *, source: str = "classify") -> PlanItem:
    """Пункт плана по статической таблице «интент → части»."""
    specialist, money = INTENT_PARTS[intent_item.intent]
    return PlanItem(
        id=item_id,
        intent=intent_item,
        specialist=specialist,
        money=money,
        status="PENDING",
        wave=None,
        source=source,  # type: ignore[arg-type]
    )


def build_plan(classification: ClassifyOutput) -> dict[str, PlanItem]:
    """Собирает план из классификации. OTHER пункта не порождает
    (раздел 4): композер пишет секцию «вне компетенции» без plan_item_id."""
    plan: dict[str, PlanItem] = {}
    for index, intent_item in enumerate(classification.classification.intents, start=1):
        if intent_item.intent == "OTHER":
            continue
        plan[f"p{index}"] = make_plan_item(f"p{index}", intent_item)
    return plan


def merge_plan(
    plan: dict[str, PlanItem],
    classification: ClassifyOutput,
    latest_reports: dict[str, SpecialistReport],
) -> tuple[dict[str, PlanItem], list[str]]:
    """Правила слияния при полной пересборке классификации (раздел 4).

    Возвращает обновлённый план и список человекочитаемых заметок о слиянии
    (для журнала). Пункты сопоставляются по интенту и номеру заказа: два
    возврата по разным заказам — два пункта.
    """
    notes: list[str] = []
    merged: dict[str, PlanItem] = {item_id: item.model_copy() for item_id, item in plan.items()}
    used_ids = set(merged.keys())

    def _next_id() -> str:
        n = 1
        while f"p{n}" in used_ids:
            n += 1
        used_ids.add(f"p{n}")
        return f"p{n}"

    matched: set[str] = set()
    for intent_item in classification.classification.intents:
        if intent_item.intent == "OTHER":
            continue
        existing = _find_match(merged, intent_item, matched)
        if existing is None:
            item_id = _next_id()
            merged[item_id] = make_plan_item(item_id, intent_item)
            matched.add(item_id)
            notes.append(f"{item_id}: новый интент {intent_item.intent} → пункт PENDING")
            continue
        matched.add(existing.id)
        if existing.status in ("RESOLVED", "PARTIAL", "FAILED", "ESCALATED"):
            notes.append(f"{existing.id}: интент {intent_item.intent} остался, статус {existing.status} сохранён")
        elif existing.status in ("PENDING", "NEEDS_CLARIFICATION", "WITHDRAWN", "IN_PROGRESS"):
            # Решённое не переоткрывается; недорешённое возвращается в PENDING —
            # специалист получит новый текст клиента.
            existing.status = "PENDING"
            existing.intent = intent_item
            existing.money_settled = False
            notes.append(f"{existing.id}: интент {intent_item.intent} возвращён в PENDING")

    for item in merged.values():
        if item.id in matched or item.status == "WITHDRAWN":
            continue
        if _actions_done(latest_reports.get(item.id)):
            # Интент исчез, но действие уже выполнено — оставляем как есть;
            # композер обязан упомянуть сделанное.
            notes.append(f"{item.id}: интент исчез, действия исполнены — пункт сохранён")
            continue
        item.status = "WITHDRAWN"
        notes.append(f"{item.id}: интент {item.intent.intent} исчез — пункт WITHDRAWN")

    return merged, notes


def _find_match(plan: dict[str, PlanItem], intent_item: IntentItem, matched: set[str]) -> PlanItem | None:
    """Свободный пункт с тем же интентом; разные номера заказа — разные пункты."""
    order_id = intent_item.entities.get("order_id")
    same_intent = [i for i in plan.values() if i.intent.intent == intent_item.intent and i.id not in matched]
    for item in same_intent:
        if item.intent.entities.get("order_id") == order_id:
            return item
    for item in same_intent:
        if order_id is None or item.intent.entities.get("order_id") is None:
            return item
    return None


def _actions_done(report: SpecialistReport | None) -> bool:
    """Было ли что-то реально сделано по пункту (для правила «интент исчез»)."""
    if report is None:
        return False
    return any(action.status == "DONE" for action in report.actions)


def latest_reports(reports: list[SpecialistReport]) -> dict[str, SpecialistReport]:
    """Актуальный отчёт пункта — последний по plan_item_id (раздел 3)."""
    result: dict[str, SpecialistReport] = {}
    for report in reports:
        result[report.plan_item_id] = report
    return result


def money_part_pending(item: PlanItem, report: SpecialistReport | None) -> bool:
    """Денежная часть пункта ещё не закрыта: у пункта есть денежная часть и
    последний отчёт либо без денежных действий (BillingAgent ещё не готовил
    операции), либо с незакрытыми денежными действиями."""
    if not item.money or item.money_settled or item.status in _NO_MONEY_ITEM_STATUSES:
        return False
    if report is None:
        return True
    money_actions = [action for action in report.actions if action.kind in MONEY_KINDS]
    if not money_actions:
        return True
    return any(action.status not in _SETTLED_ACTION_STATUSES for action in money_actions)


def specialist_part_pending(item: PlanItem) -> bool:
    """Неденежная часть пункта ждёт специалиста."""
    return item.specialist is not None and item.status == "PENDING"


def pending_specialist_wave(plan: dict[str, PlanItem]) -> dict[str, list[PlanItem]]:
    """Разбивает неденежные пункты ожидания по специалистам — по одному
    Send на специалиста (раздел 5)."""
    fan: dict[str, list[PlanItem]] = {}
    for item in plan.values():
        if specialist_part_pending(item):
            fan.setdefault(item.specialist or "", []).append(item)
    return fan


def has_money_wave(plan: dict[str, PlanItem], reports: list[SpecialistReport]) -> bool:
    """Нужна ли денежная волна: есть пункт с незакрытой денежной частью."""
    actual = latest_reports(reports)
    return any(money_part_pending(item, actual.get(item.id)) for item in plan.values())


def is_money_only(item: PlanItem) -> bool:
    """Пункт без специалиста: только денежная часть (PAYMENT_REFUND,
    SUBSCRIPTION_MANAGE)."""
    return item.specialist is None and item.money
