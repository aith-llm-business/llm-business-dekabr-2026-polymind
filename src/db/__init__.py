"""Слой доступа к SQLite: схема, соединения, репозитории.

Здесь живут доменные таблицы (клиенты, заказы, платежи, подписки —
синтетика из data/synth) и таблицы журнала и очередей из раздела 16
(docs/architecture.md): router_calls, specialist_reports, money_operations,
approval_requests, approval_decisions, escalations, ticket_inbox,
ticket_outcomes и представление intent_mix.
"""
