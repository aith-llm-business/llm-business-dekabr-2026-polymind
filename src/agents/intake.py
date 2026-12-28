"""intake: профиль клиента и память (код, без модели) — разделы 2 и 11.

Подтягивает профиль из SQLite, топ-k фактов из долгосрочной памяти (Qdrant,
фильтр по customer_id) и последние обращения клиента из SQLite, собирает
ClientContext. Один вызов модели эмбеддингов на обращение — внутри
MemoryClient. Недоступная память не валит тикет: контекст собирается из
того, что доступно.
"""

import json

from langchain_core.runnables import RunnableConfig

from agents.runtime import get_store
from agents.schemas import ClientContext, CustomerProfile, RecentTicket
from agents.state import TicketState
from db.store import Store


def recent_tickets_from_store(store: Store, customer_id: str, *, limit: int = 3) -> list[RecentTicket]:
    """Последние обращения клиента из SQLite (ticket_outcomes, раздел 11).

    Связь тикета с клиентом хранится в ticket_outcomes.customer_id.
    """
    rows = store.conn.execute(
        "SELECT ticket_id, outcome, created_at, intents FROM ticket_outcomes"
        " WHERE customer_id = ? ORDER BY outcome_id DESC LIMIT ?",
        (customer_id, limit),
    ).fetchall()
    result = []
    for row in rows:
        try:
            intents = [str(value) for value in json.loads(row["intents"] or "[]")]
        except json.JSONDecodeError:
            intents = []
        result.append(
            RecentTicket(
                ticket_id=row["ticket_id"],
                outcome=row["outcome"],
                finished_at=row["created_at"],
                intents=intents,
            )
        )
    return result


async def intake(state: TicketState, config: RunnableConfig | None = None) -> dict:
    """Узел intake: собирает ClientContext до роутера."""
    store = get_store()
    customer_id = state["customer_id"]
    profile_row = store.get_customer(customer_id)
    profile = CustomerProfile.model_validate(profile_row) if profile_row else None

    messages = state.get("client_messages") or []
    query = messages[-1].text if messages else customer_id

    from memory.qdrant_memory import MemoryClient

    memory = MemoryClient()
    facts, similar_resolved = memory.load_customer_context(customer_id, query)
    recent = recent_tickets_from_store(store, customer_id)

    context = ClientContext(
        profile=profile,
        memory_facts=list(facts) + list(similar_resolved),
        recent_tickets=recent,
    )
    return {"context": context}
