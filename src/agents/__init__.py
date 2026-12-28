"""Мультиагентная система первой линии поддержки (docs/architecture.md).

Публичные точки входа: build_graph (сборка графа), SupportEngine (движок
запуска), заглушки LLM и пер-сценарные сценарии для прогонов без реальных
моделей.
"""

from agents.engine import RunResult, SupportEngine
from agents.graph import build_graph

__all__ = ["RunResult", "SupportEngine", "build_graph"]
