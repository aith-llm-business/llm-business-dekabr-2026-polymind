"""Прогон пайплайна «вопрос → поиск → черновик ответа» на нескольких моделях (чекпоинт 3).

Пайплайн — сценарий ProductExpertAgent в минимальном виде:
1. search_kb(вопрос, top_k=5) — гибридный поиск чекпоинта 2 (Qdrant + FRIDA, локально);
2. один вызов LLM с промптом src/agents/prompts/product_answer_draft.md: черновик ответа клиенту
   со ссылками на фрагменты, либо NOT_IN_KB / CLARIFY — передать оператору.

Один вопрос — один запуск. Время запуска — по часам от старта до результата
или ошибки: поиск, ожидание API, повторы. Повторы: до 2 сверх первого вызова —
при ошибке API и при невалидном JSON (такой вызов оплачен и входит в токены).

Запуск из корня репозитория (нужны make up && make index и ключ в .env):
    uv run --env-file .env python eval/economics/run_pipeline.py
    uv run --env-file .env python eval/economics/run_pipeline.py --models gpt-oss-20b --limit 3

Пишет (дозапись, уже сделанные run_id пропускаются):
    eval/economics/results/journal.jsonl — строка на запуск;
    eval/economics/results/calls.jsonl   — строка на каждый вызов модели (детализация).
"""

# ruff: noqa: E501 — длинные строки — тексты отчёта на русском

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from openai import BadRequestError, OpenAI, RateLimitError

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from retrieval.kb_search import format_context, search_kb  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TESTSETS = {
    "clean": REPO_ROOT / "eval" / "retrieval" / "testset_clean.jsonl",
    "dirty": REPO_ROOT / "eval" / "retrieval" / "testset_dirty_rewritten.jsonl",
}
TOP_K = 5
TEMPERATURE = 0.0
MAX_TOKENS = 2000
MAX_ATTEMPTS = 3  # первый вызов + 2 повтора
RATE_LIMIT_WAIT_S = 60  # пауза после 429: столько просит курсовой прокси
STATUSES = {"ANSWER", "NOT_IN_KB", "CLARIFY"}

_write_lock = threading.Lock()


def load_prices() -> dict[str, Any]:
    return yaml.safe_load((HERE / "prices.yaml").read_text(encoding="utf-8"))


def call_cost_usd(price: dict[str, float], input_tokens: int, cached: int, output_tokens: int) -> float:
    """Стоимость вызова без двойного счёта кэша: кэшированные входят в input."""
    fresh = max(input_tokens - cached, 0)
    return (
        fresh * price["input_per_mtok"]
        + cached * price["cache_read_per_mtok"]
        + output_tokens * price["output_per_mtok"]
    ) / 1_000_000


def parse_answer(text: str) -> dict[str, Any] | None:
    """JSON из ответа модели; допускает обёртку ```json и текст вокруг."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("status") not in STATUSES:
        return None
    sources = data.get("sources") or []
    if not isinstance(sources, list):
        return None
    data["sources"] = [str(s).strip().strip("{}").lstrip("#") for s in sources]
    return data


def is_solved(case: dict[str, Any], answer: dict[str, Any] | None) -> tuple[bool, str]:
    """Критерий «задача решена», зафиксирован до прогона (README)."""
    if answer is None:
        return False, "нет валидного ответа"
    if case["pass_rule"] == "empty":
        ok = answer["status"] in {"NOT_IN_KB", "CLARIFY"}
        return ok, "передано оператору / уточнение" if ok else "ответила на вопрос без ответа в базе"
    expected = set(case["expected_ids"])
    if answer["status"] != "ANSWER":
        return False, f"{answer['status']} при ответе в базе"
    missing = expected - set(answer["sources"])
    return (not missing), ("все эталонные источники" if not missing else f"нет источников: {sorted(missing)}")


def usage_numbers(usage: Any) -> dict[str, Any]:
    """Токены и (если прокси отдаёт) стоимость из usage ответа API."""
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "cached_tokens": 0, "reasoning_tokens": 0}
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    extra = getattr(usage, "model_extra", None) or {}
    return {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "cached_tokens": (getattr(prompt_details, "cached_tokens", None) or 0) if prompt_details else 0,
        "reasoning_tokens": (getattr(completion_details, "reasoning_tokens", None) or 0) if completion_details else 0,
        "reported_cost_usd": extra.get("cost"),
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with _write_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_one(
    client: OpenAI, model_key: str, spec: dict[str, Any], testset: str, case: dict[str, Any], prompt: str, run_tag: str
) -> None:
    run_id = f"{run_tag}:{model_key}:{testset}:{case['id']}"
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    t0 = time.perf_counter()

    search_error = None
    chunks = []
    try:
        chunks = search_kb(case["query"], TOP_K)
    except Exception as exc:  # noqa: BLE001 — сбой поиска фиксируется как исход запуска
        search_error = f"{type(exc).__name__}: {exc}"[:200]
    search_s = time.perf_counter() - t0

    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": f"Вопрос клиента:\n{case['query']}\n\nФрагменты базы знаний:\n{format_context(chunks)}",
        },
    ]

    temperature = spec.get("temperature", TEMPERATURE)
    calls: list[dict[str, Any]] = []
    answer = None
    last_error = search_error
    if search_error is None:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            c0 = time.perf_counter()
            row: dict[str, Any] = {"run_id": run_id, "attempt": attempt, "model": spec["api_model"]}
            try:
                resp = client.chat.completions.create(
                    model=spec["api_model"],
                    messages=messages,
                    max_tokens=MAX_TOKENS,
                    **({} if temperature is None else {"temperature": temperature}),
                )
                text = resp.choices[0].message.content or ""
                row.update(usage_numbers(resp.usage))
                row["served_model"] = resp.model
                answer = parse_answer(text)
                row["error"] = None if answer else "невалидный JSON"
                row["raw_text"] = text[:2000]
            except Exception as exc:  # noqa: BLE001 — ошибка API: вызов не оплачен, токенов нет
                row.update(usage_numbers(None))
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                fatal = isinstance(exc, BadRequestError)
                rate_limited = isinstance(exc, RateLimitError)
            else:
                fatal = rate_limited = False
            row["latency_s"] = round(time.perf_counter() - c0, 3)
            row["cost_usd"] = call_cost_usd(
                spec, row["input_tokens"] or 0, row["cached_tokens"] or 0, row["output_tokens"] or 0
            )
            calls.append(row)
            append_jsonl(RESULTS / "calls.jsonl", row)
            if answer is not None or fatal:
                last_error = row["error"]
                break
            last_error = row["error"]
            # 429 курсового прокси: он просит подождать минуту — ждём, ожидание входит во время запуска
            time.sleep(RATE_LIMIT_WAIT_S if rate_limited else 2 * attempt)

    duration_s = time.perf_counter() - t0
    solved, reason = is_solved(case, answer) if search_error is None else (False, "сбой поиска")

    def total(key: str) -> int:
        return sum(c.get(key) or 0 for c in calls)

    journal_row = {
        "run_id": run_id,
        "example_id": case["id"],
        "testset": testset,
        "category": case["category"],
        "model": model_key,
        "api_model": spec["api_model"],
        "served_model": calls[-1].get("served_model") if calls else None,
        "status": "ok" if answer is not None else "error",
        "error": None if answer is not None else last_error,
        "answer_status": answer["status"] if answer else None,
        "solved": solved,
        "solved_reason": reason,
        "duration_s": round(duration_s, 3),
        "search_s": round(search_s, 3),
        "llm_calls": len(calls),
        "input_tokens": total("input_tokens"),
        "cached_tokens": total("cached_tokens"),
        "output_tokens": total("output_tokens"),
        "reasoning_tokens": total("reasoning_tokens"),
        "cost_usd": sum(c["cost_usd"] for c in calls),
        "reported_cost_usd": (
            sum(c["reported_cost_usd"] for c in calls)
            if calls and all(c.get("reported_cost_usd") is not None for c in calls)
            else None
        ),
        "retrieved_ids": [c.chunk_id for c in chunks],
        "expected_ids": case["expected_ids"],
        "sources": answer["sources"] if answer else [],
        "answer": answer["answer"] if answer else None,
        "settings": {
            "temperature": temperature,
            "max_tokens": MAX_TOKENS,
            "top_k": TOP_K,
            "max_attempts": MAX_ATTEMPTS,
        },
        "started_at": started_at,
    }
    append_jsonl(RESULTS / "journal.jsonl", journal_row)
    mark = "✓" if solved else "✗"
    print(
        f"{mark} {model_key:18s} {testset:5s} {case['id']}  {duration_s:5.1f}s  calls={len(calls)}  {reason}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", help="ключи моделей из prices.yaml (по умолчанию все)")
    parser.add_argument("--testsets", nargs="*", default=list(TESTSETS), choices=list(TESTSETS))
    parser.add_argument("--limit", type=int, default=None, help="первые N вопросов каждого набора (смок)")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="сколько моделей гонять одновременно; по умолчанию 1 — параллельные запросы упираются в лимит частоты прокси (429)",
    )
    parser.add_argument("--run-tag", default="cp3", help="префикс run_id; смена тега — новый прогон")
    args = parser.parse_args()

    api_key, base_url = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_BASE_URL") or None
    if not api_key:
        print("Нет LLM_API_KEY: заполните .env (см. .env.example)", file=sys.stderr)
        return 2
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120, max_retries=0)

    prices = load_prices()["models"]
    model_keys = args.models or list(prices)
    prompt = (REPO_ROOT / "src" / "agents" / "prompts" / "product_answer_draft.md").read_text(encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    journal = RESULTS / "journal.jsonl"
    if journal.exists():
        done = {json.loads(line)["run_id"] for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()}

    cases: list[tuple[str, dict[str, Any]]] = []
    for name in args.testsets:
        rows = [json.loads(line) for line in TESTSETS[name].read_text(encoding="utf-8").splitlines() if line.strip()]
        cases += [(name, row) for row in rows[: args.limit]]

    def worker(model_key: str) -> None:
        # Внутри модели запуски идут последовательно: время одного запуска не
        # искажается собственной очередью. Модели — по очереди (--workers 1).
        for testset, case in cases:
            if f"{args.run_tag}:{model_key}:{testset}:{case['id']}" in done:
                continue
            run_one(client, model_key, prices[model_key], testset, case, prompt, args.run_tag)

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(model_keys)))) as pool:
        list(pool.map(worker, model_keys))
    print(f"Журнал: {journal.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
