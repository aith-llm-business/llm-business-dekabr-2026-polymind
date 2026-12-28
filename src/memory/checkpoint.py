"""Краткосрочная память — чекпойнтер LangGraph на SQLite (раздел 11).

AsyncSqliteSaver — асинхронный вариант: синхронный держит одно соединение
под общим замком и на несколько потоков не рассчитан (раздел 12). Одна ветка
— один тикет (thread_id = ticket_id); from_conn_string возвращает
асинхронный контекстный менеджер — движок владеет им на время жизни.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@asynccontextmanager
async def open_checkpointer(db_path: str | Path) -> AsyncIterator[AsyncSqliteSaver]:
    """Открывает AsyncSqliteSaver на время жизненного цикла движка.

    Использование: ``async with open_checkpointer(path) as saver: graph =
    build_graph().compile(checkpointer=saver)``.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        yield saver
