"""Маршрут ASK_CLIENT и эскалация (§21): вопрос клиенту уходит напрямую из
выхода классификации без вызова композера; третий раунд вопросов на тикет
заменяется эскалацией; при эскалации пакет записан в escalations,
уведомление с готовыми ответами ушло клиенту, куратор отработал."""

from agents.engine import SupportEngine
from agents.schemas import (
    Classification,
    ClassifyOutput,
    CuratorOutput,
    EscalationPackage,
    IntentItem,
)
from tests.conftest import scenario_of


def ask_client_output(question: str) -> ClassifyOutput:
    return ClassifyOutput(
        classification=Classification(
            intents=[IntentItem(intent="OTHER", brief="непонятный вопрос")],
            urgency="LOW",
            sentiment="NEUTRAL",
        ),
        route="ASK_CLIENT",
        question=question,
        reason="недостаточно данных для маршрута",
    )


async def run_round(store, tmp_path, ticket_id, scenario, text):
    """Один раунд диалога: новый тикет или ответ клиента (новый запуск графа)."""
    engine = SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db")
    await engine.__aenter__()
    try:
        if ticket_id is None:
            return await engine.start_ticket("cust-anna", text, scenario=scenario), engine
        return await engine.respond(ticket_id, text, scenario=scenario), engine
    finally:
        pass


async def test_ask_client_question_direct_and_budget_escalation(store, tmp_path):
    """Три раунда вопросов: первые два — вопрос клиенту напрямую, третий —
    эскалация по исчерпанному бюджету."""
    # Раунд 1
    scenario1 = scenario_of(router_classify=[ask_client_output("Уточните номер заказа")])
    result1, engine1 = await run_round(store, tmp_path, None, scenario1, "Что-то с моим заказом")
    try:
        assert result1.status == "WAITING_CLIENT", result1.state.get("next_step")
        assert result1.state["classification"].route == "ASK_CLIENT"
        assert result1.state["classification"].question == "Уточните номер заказа"
        assert result1.state["counters"].ask_client_rounds == 1
        # Вопрос ушёл напрямую из классификации — композер не вызывался
        assert result1.state["responses"] == []
    finally:
        await engine1.__aexit__(None, None, None)

    # Раунд 2: клиент ответил, снова не хватает данных
    scenario2 = scenario_of(router_classify=[ask_client_output("Уточните, что именно случилось")])
    result2, engine2 = await run_round(
        store, tmp_path, result1.ticket_id, scenario2, "Заказ номер не помню, просто долго едет"
    )
    try:
        assert result2.status == "WAITING_CLIENT", result2.state.get("next_step")
        assert result2.state["counters"].ask_client_rounds == 2
        assert result2.state["responses"] == []
    finally:
        await engine2.__aexit__(None, None, None)

    # Раунд 3: бюджет вопросов исчерпан — код роутера меняет маршрут на ESCALATE
    scenario3 = scenario_of(
        router_classify=[ask_client_output("Ещё вопрос")],
        escalation=[
            EscalationPackage(
                summary="Клиент не может описать проблему, данных для обработки нет.",
                actions_done=[],
                open_questions=["Выяснить у клиента суть обращения"],
                client_notice="Обращение передано старшему оператору.",
                reason="BUDGET_EXCEEDED",
                urgency="LOW",
            )
        ],
        curator=[CuratorOutput(facts=[])],
    )
    result3, engine3 = await run_round(store, tmp_path, result1.ticket_id, scenario3, "Ну не знаю, помогите")
    try:
        assert result3.status == "ESCALATED", result3.state.get("next_step")
        assert result3.state["classification"].route == "ESCALATE"
        assert result3.state["escalation"] is not None
        # Уведомление клиенту — из пакета эскалации, мимо композера
        assert result3.state["responses"] == []
        package = store.conn.execute("SELECT * FROM escalations").fetchone()
        assert package is not None
        assert package["reason"] == "BUDGET_EXCEEDED"
        assert "передано" in result3.state["escalation"].client_notice.lower()
        # Куратор отработал по эскалированному тикету
        outcomes = store.get_outcomes(result3.ticket_id)
        assert outcomes[-1]["outcome"] == "ESCALATED"
    finally:
        await engine3.__aexit__(None, None, None)
