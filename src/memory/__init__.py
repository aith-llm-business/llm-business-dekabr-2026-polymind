"""Долгосрочная память и чекпойнтер (раздел 11).

Qdrant с тремя коллекциями: kb_docs (реализовано в чекпоинте 2),
customer_facts и resolved_tickets — пишет MemoryCurator, читает intake.
Поиск по памяти всегда фильтруется по customer_id. Краткосрочная память —
AsyncSqliteSaver (checkpoint.py).
"""
