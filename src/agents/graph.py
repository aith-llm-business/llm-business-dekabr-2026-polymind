"""Сборка графа оркестрации (раздел 2).

Модель вызывается только внутри router, агентов-специалистов, composer,
escalation и curator. Всё остальное — код: intake, план, волны,
decision_gate, денежный контур, проверки политики. Переходы — условные
рёбра по next_step; веер неденежной волны — Send по одному на специалиста.
"""

from langgraph.graph import END, START, StateGraph

from agents.composer import composer, route_after_composer
from agents.curator import curator
from agents.decision_gate import decision_gate, route_after_decision_gate
from agents.escalation import escalation
from agents.intake import intake
from agents.money_nodes import money_check, money_execute, money_pause
from agents.router import route_after_router, router
from agents.specialists import billing_agent, orders_agent, product_expert_agent
from agents.state import TicketState


def build_graph() -> StateGraph:
    """Собирает граф SupportTriage без чекпойнтера: компиляция — в движке
    запуска (чекпойнтер AsyncSqliteSaver открывается контекстным менеджером)."""
    graph = StateGraph(TicketState)

    graph.add_node("intake", intake)
    graph.add_node("router", router)
    graph.add_node("decision_gate", decision_gate)
    graph.add_node("orders_agent", orders_agent)
    graph.add_node("product_expert_agent", product_expert_agent)
    graph.add_node("billing_agent", billing_agent)
    graph.add_node("money_check", money_check)
    graph.add_node("money_pause", money_pause)
    graph.add_node("money_execute", money_execute)
    graph.add_node("composer", composer)
    graph.add_node("escalation", escalation)
    graph.add_node("curator", curator)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "router")

    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"decision_gate": "decision_gate", "escalation": "escalation", END: END},
    )

    # Веер неденежной волны: route_after_decision_gate возвращает список Send
    graph.add_conditional_edges(
        "decision_gate",
        route_after_decision_gate,
        {
            "orders_agent": "orders_agent",
            "product_expert_agent": "product_expert_agent",
            "billing_agent": "billing_agent",
            "composer": "composer",
            "escalation": "escalation",
        },
    )

    graph.add_edge("orders_agent", "decision_gate")
    graph.add_edge("product_expert_agent", "decision_gate")
    graph.add_edge("billing_agent", "money_check")
    graph.add_edge("money_check", "decision_gate")
    graph.add_edge("money_pause", "money_execute")
    graph.add_edge("money_execute", "decision_gate")

    graph.add_conditional_edges(
        "composer",
        route_after_composer,
        {"curator": "curator", "money_pause": "money_pause", END: END},
    )

    graph.add_edge("escalation", "curator")
    graph.add_edge("curator", END)
    return graph
