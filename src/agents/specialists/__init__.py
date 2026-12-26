"""Специалисты (раздел 6): ORDERS, PRODUCT_EXPERT, BILLING — узлы-обёртки
над агентами. Общие правила в specialists/base.py.
"""

from langchain_core.runnables import RunnableConfig

from agents.specialists.base import run_specialist
from agents.state import TicketState
from tools.billing import BILLING_TOOLS
from tools.kb import KB_TOOLS
from tools.orders import ORDERS_TOOLS


async def orders_agent(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """OrdersAgent: статус заказа, отмена, возврат, потеря посылки."""
    return await run_specialist(
        name="ORDERS",
        tools=ORDERS_TOOLS,
        prompt_file="orders_agent.md",
        state=state,
        config=config,
    )


async def product_expert_agent(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """ProductExpertAgent: вопросы о товарах и правилах через search_kb."""
    return await run_specialist(
        name="PRODUCT_EXPERT",
        tools=KB_TOOLS,
        prompt_file="product_expert.md",
        state=state,
        config=config,
    )


async def billing_agent(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """BillingAgent: платежи и подписки — только чтение и предпросмотр;
    операции готовит, деньги исполняет денежный контур."""
    return await run_specialist(
        name="BILLING",
        tools=BILLING_TOOLS,
        prompt_file="billing_agent.md",
        state=state,
        config=config,
    )
