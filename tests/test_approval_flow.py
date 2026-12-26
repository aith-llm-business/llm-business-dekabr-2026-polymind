"""Заявки на подтверждение: живой цикл с заглушкой оператора — подтверждение,
отклонение, правка; перезапуск процесса во время паузы; два оператора на
заявку (claim); очередь сообщений тикета (разделы 8, 12, 17, опыты §21)."""

from decimal import Decimal

from agents.engine import SupportEngine
from agents.llm_stubs import RoleScript
from agents.operator_stub import STUB_OPERATOR_ID, decide_interrupt, run_with_stub_operator
from agents.schemas import (
    Classification,
    ClassifyOutput,
    ComposedResponse,
    CuratorOutput,
    IntentItem,
    ResponseSection,
)
from tests.conftest import scenario_of
from tests.test_smoke_multi_intent import (
    MULTI_OUTPUT,
    billing_script,
    composer_waiting,
    orders_script,
    product_script,
)


def composer_final_after_approval() -> RoleScript:
    """FINAL после решения оператора: суммы из client_points контура."""
    return RoleScript(
        raw=[],
        structured=[
            ComposedResponse(
                mode="FINAL",
                intro="Итоги по обращению.",
                sections=[
                    ResponseSection(
                        plan_item_id="p1",
                        text=(
                            "Возврат за товар 7990 ₽ исполнен после подтверждения оператора;"
                            " деньги за подписку 299 ₽ вернулись сразу."
                        ),
                    ),
                    ResponseSection(
                        plan_item_id="p2",
                        text="Подписка отменена, платёж 299 ₽ возвращён.",
                    ),
                ],
                outro="Спасибо за терпение.",
            )
        ],
    )


async def start_paused_ticket(store, tmp_path):
    """Доводит мульти-интентный тикет до паузы подтверждения (как в смоке волны 2)."""
    scenario = scenario_of(
        router_classify=[MULTI_OUTPUT],
        **{
            "specialist:ORDERS": orders_script(),
            "specialist:PRODUCT_EXPERT": product_script(),
            "specialist:BILLING": billing_script(),
        },
        composer=composer_waiting(),
        curator=[CuratorOutput(facts=[])],
    )
    engine = SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db")
    await engine.__aenter__()
    result = await engine.start_ticket(
        "cust-boris",
        "Заказ ord-2001 не пришёл, отмените подписку и верните деньги.",
        scenario=scenario,
    )
    assert result.status == "INTERRUPTED"
    return engine, result


async def test_operator_stub_approves_and_executes(store, tmp_path):
    """§21: interrupt замечен драйвером, решение записано в approval_decisions
    с operator_id=eval_stub, граф возобновился, money_execute исполнил."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await run_with_stub_operator(engine, result, policy="approve_all", scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "APPROVED" and request["decided_at"]
    decisions = store.get_decisions(request["request_id"])
    assert decisions[-1]["operator_id"] == STUB_OPERATOR_ID
    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "DONE"
    assert Decimal(str(ops["REFUND_GOODS"]["amount"])) == Decimal("7990")
    # После паузы клиент получил финальный ответ по всем пунктам
    assert final.state["responses"][-1].mode == "FINAL"
    # Подписка отменена в доменной базе
    subscription = store.get_subscription("cust-boris")
    assert subscription["status"] == "cancelled"


async def test_operator_rejection_does_not_execute(store, tmp_path):
    """Отклонение оператора: операция не исполняется, пункт закрывается PARTIAL."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await run_with_stub_operator(engine, result, policy="reject_all", scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "REJECTED_BY_OPERATOR"
    # Товар не возвращался: строка платежа осталась оплаченной
    assert store.get_payment_line("pl-2001-goods")["status"] == "paid"
    # Пункт плана закрыт со статусом PARTIAL (раздел 8, решения оператора)
    plan = final.state["plan"]
    delivery_item = next(item for item in plan.values() if item.intent.intent == "DELIVERY_ISSUE")
    assert delivery_item.status == "PARTIAL"
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "REJECTED"


async def test_operator_edit_executes_reduced_amount(store, tmp_path):
    """Правка оператора: исполняется с уменьшенной суммой; завысить нельзя."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await run_with_stub_operator(engine, result, policy="edit_first", scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)

    ops = {row["kind"]: row for row in store.get_money_operations(final.ticket_id)}
    assert ops["REFUND_GOODS"]["status"] == "DONE"
    # 7990 / 2 = 3995 — правка оператора
    assert Decimal(str(ops["REFUND_GOODS"]["amount"])) == Decimal("3995")


async def test_process_restart_during_pause_resumes_from_checkpoint(store, tmp_path):
    """§21: перезапуск процесса во время паузы — новый движок на тех же базах
    возобновляет тикет; заявка на месте; исполненное не дублируется."""
    engine1, result = await start_paused_ticket(store, tmp_path)
    request = store.latest_approval_request(result.ticket_id)
    assert request is not None and request["status"] == "PENDING"
    await engine1.__aexit__(None, None, None)

    # Новый процесс: новый экземпляр движка на тех же файлах
    engine2 = SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db")
    await engine2.__aenter__()
    try:
        # Решение оператора записано вторым процессом (заявка пережила рестарт)
        payload = result.interrupts[0]
        decide_interrupt(engine2.store, payload, policy="approve_all")
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await engine2.resume(result.ticket_id, scenario=resume_scenario)
    finally:
        await engine2.__aexit__(None, None, None)

    assert final.status == "RESOLVED", final.state.get("next_step")
    ops = store.get_money_operations(final.ticket_id)
    # CANCEL_SUBSCRIPTION и REFUND_SUBSCRIPTION исполнены до паузы по одному разу,
    # REFUND_GOODS — после возобновления; дублей нет
    kinds = [op["kind"] for op in ops]
    assert kinds.count("CANCEL_SUBSCRIPTION") == 1
    assert kinds.count("REFUND_SUBSCRIPTION") == 1
    assert kinds.count("REFUND_GOODS") == 1


async def test_client_message_during_pause_goes_to_inbox(store, tmp_path):
    """§21: сообщение клиента во время паузы лежит в очереди тикета;
    заявка не отменяется; после завершения запуска — новый прогон."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        # Клиент пишет во время паузы
        queued = await engine.respond(result.ticket_id, "И подтвердите, пожалуйста, отмену подписки")
        assert queued.status == "WAITING_APPROVAL"
        rows = list(store.conn.execute("SELECT * FROM ticket_inbox WHERE consumed = 0"))
        assert len(rows) == 1

        # Оператор подтверждает; после завершения запуска очередь разбирается
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
            router_classify=[
                ClassifyOutput(
                    classification=Classification(
                        intents=[IntentItem(intent="OTHER", brief="благодарность")],
                        urgency="LOW",
                        sentiment="NEUTRAL",
                    ),
                    route="ASK_CLIENT",
                    question="Подтверждение получено, нужен ли ещё ответ по возврату товара?",
                    reason="в обращении нет новой содержательной темы",
                )
            ],
        )
        final = await run_with_stub_operator(engine, result, policy="approve_all", scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "WAITING_CLIENT", final.state.get("next_step")
    # Очередь разобрана: сообщение обработано новым запуском (intake+router)
    remaining = list(store.conn.execute("SELECT * FROM ticket_inbox WHERE consumed = 0"))
    assert remaining == []
    # Заявка не отменена сообщением клиента
    request = store.latest_approval_request(final.ticket_id)
    assert request["status"] == "APPROVED"


async def test_two_operators_claim_race(store, tmp_path):
    """§21: два оператора на одну заявку — второй видит «взята другим»;
    по истечении срока claim заявку может взять другой."""
    _engine, result = await start_paused_ticket(store, tmp_path)
    request_id = result.interrupts[0]["request_id"]
    try:
        ok_first, status_first = store.claim_request(request_id, "operator-1", claim_minutes=15)
        assert ok_first and status_first == "CLAIMED"
        ok_second, status_second = store.claim_request(request_id, "operator-2", claim_minutes=15)
        assert not ok_second and status_second == "CLAIMED_BY_OTHER"
        # Возобновляет только владелец claim
        assert store.get_approval_request(request_id)["claimed_by"] == "operator-1"
        # Истёкший claim возвращается в очередь и берётся другим оператором
        store.conn.execute(
            "UPDATE approval_requests SET claim_expires_at = '2026-01-01T00:00:00+00:00' WHERE request_id = ?",
            (request_id,),
        )
        ok_again, status_again = store.claim_request(request_id, "operator-2", claim_minutes=15)
        assert ok_again and status_again == "CLAIMED_EXPIRED"
        assert store.get_approval_request(request_id)["claimed_by"] == "operator-2"
    finally:
        await _engine.__aexit__(None, None, None)


async def test_approval_request_not_duplicated_on_reentry(store, tmp_path):
    """§21: заявка не дублируется при возобновлении (ключ «тикет:волна»);
    interrupt ровно один."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        request_id = result.interrupts[0]["request_id"]
        decide_interrupt(engine.store, result.interrupts[0], policy="approve_all")
        resume_scenario = scenario_of(
            composer=composer_final_after_approval(),
            curator=[CuratorOutput(facts=[])],
        )
        final = await engine.resume(result.ticket_id, scenario=resume_scenario)
    finally:
        await engine.__aexit__(None, None, None)
    requests = list(store.conn.execute("SELECT * FROM approval_requests"))
    assert len(requests) == 1 and requests[0]["request_id"] == request_id
    assert final.status == "RESOLVED"
