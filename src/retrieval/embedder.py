"""HTTP-клиент к сервису эмбеддингов (services/embedder).

Клиент ничего не знает о модели и её префиксах: правильный префикс
(search_query / search_document) навешивается внутри сервиса. Ядро
остаётся лёгким — sentence-transformers нужен только embedder'у.
"""

import os
from typing import Literal

import httpx

EmbedTask = Literal["search_query", "search_document", "paraphrase"]

DEFAULT_EMBEDDER_URL = "http://localhost:8100"


class EmbedderError(RuntimeError):
    """Сервис эмбеддингов недоступен или вернул ошибку."""


class EmbedderClient:
    """Синхронный клиент: CLI, eval и indexer вызывают поиск из обычного кода."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0):
        url = base_url or os.getenv("EMBEDDER_URL", DEFAULT_EMBEDDER_URL)
        self.base_url = url.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

    def get_embeddings(self, texts: list[str], task: EmbedTask) -> list[list[float]]:
        if not texts:
            raise EmbedderError("Список текстов для эмбеддинга пуст")
        try:
            response = self._client.post(f"{self.base_url}/embeddings", json={"texts": texts, "task": task})
            response.raise_for_status()
            return response.json()["embeddings"]
        except httpx.HTTPStatusError as exc:
            raise EmbedderError(f"Embedder вернул {exc.response.status_code}: {exc.response.text}") from exc
        except httpx.HTTPError as exc:
            raise EmbedderError(f"Embedder недоступен по адресу {self.base_url}: {exc}") from exc
        except KeyError as exc:
            raise EmbedderError("В ответе embedder нет поля embeddings") from exc

    def health(self) -> dict:
        """Состояние сервиса; после загрузки модели содержит модель, device и dim."""
        try:
            response = self._client.get(f"{self.base_url}/health", timeout=5.0)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as exc:
            raise EmbedderError(f"Embedder недоступен по адресу {self.base_url}: {exc}") from exc

    def wait_ready(self, timeout: float = 600.0, poll_interval: float = 5.0) -> dict:
        """Ждёт загрузки модели (первый старт качает ~3.3 ГБ весов) и возвращает /health."""
        import time

        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                return self.health()
            except EmbedderError as exc:
                last_error = exc
                time.sleep(poll_interval)
        raise EmbedderError(f"Embedder не стал готов за {timeout:.0f} с: {last_error}")

    def close(self) -> None:
        self._client.close()
