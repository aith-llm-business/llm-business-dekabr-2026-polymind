"""Сквозной журнал llm_calls (раздел 16): единый учёт вызовов LLM всех
узлов тикета и сходимость метрик ticket_outcomes с журналом."""

from agents.operator_stub import run_with_stub_operator
from agents.schemas import CuratorOutput
from tests.conftest import scenario_of
from tests.test_approval_flow import composer_final_after_approval, start_paused_ticket


async def test_llm_calls_cover_all_nodes(store, tmp_path):
    """llm_calls покрывает все узлы с LLM за тикет: router, три специалиста,
    composer до и после паузы, куратора; метрики ticket_outcomes сходятся
    с журналом."""
    engine, result = await start_paused_ticket(store, tmp_path)
    try:
        resume = scenario_of(composer=composer_final_after_approval(), curator=[CuratorOutput(facts=[])])
        final = await run_with_stub_operator(engine, result, policy="approve_all", scenario=resume)
    finally:
        await engine.__aexit__(None, None, None)

    assert final.status == "RESOLVED"
    nodes = sorted(row["node"] for row in store.get_llm_calls(final.ticket_id))
    assert "router" in nodes
    assert {"specialist:ORDERS", "specialist:PRODUCT_EXPERT", "specialist:BILLING"} <= set(nodes)
    # Композер вызывается до и после паузы; каждая попытка (включая повтор
    # после провала проверки) — отдельная строка журнала
    assert nodes.count("composer") >= 2
    assert "curator" in nodes
    # Все вызовы, кроме повторов композера, распознаны
    assert all(row["valid"] == 1 for row in store.get_llm_calls(final.ticket_id) if row["node"] != "composer")
    outcome = store.get_outcomes(final.ticket_id)[-1]
    calls, tokens = store.ticket_llm_stats(final.ticket_id)
    assert outcome["model_calls"] == calls and outcome["total_tokens"] == tokens
    assert calls == len(store.get_llm_calls(final.ticket_id))
