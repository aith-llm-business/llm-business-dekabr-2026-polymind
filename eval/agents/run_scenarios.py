"""Прогон механики сценариев раздела 21 и демо-сценариев на заглушках.

Запуск: make eval-agents (или uv run python eval/agents/run_scenarios.py)

Что делает:
1. Запускает батарею демо-сценариев (src/demo/scenarios.py) на свежей копии
   синтетической базы; сценарии, требующие сервисов (Qdrant/embedder),
   идут живым search_kb.
2. Прогоняет pytest-батарею механики §21 (tests/) с кратким выводом.
3. Пишет итог в eval/agents/results/summary.json и печатает таблицу.

Метрики качества раздела 17 на заглушках не измеряются и не преследуются:
цель прогона — механика (маршруты, волны, деньги, паузы, бюджеты) и живость
сценариев. Ключи LLM не используются.
"""

import asyncio
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from db.seed import build_synth_db  # noqa: E402
from db.store import Store  # noqa: E402
from demo.cli import _run_scenario  # noqa: E402
from demo.scenarios import DemoResult, DemoScenario, collect_scenarios  # noqa: E402

RESULTS_DIR = REPO_ROOT / "eval" / "agents" / "results"

GOOD_STATUSES = {"RESOLVED", "ESCALATED", "WAITING_CLIENT", "WAITING_APPROVAL"}

# Проверки механики раздела 21 (живые сценарии на заглушках) — по файлам тестов
MECHANICS_TESTS = [
    "tests/test_money_contour.py",
    "tests/test_approval_flow.py",
    "tests/test_ask_client.py",
    "tests/test_parallel.py",
    "tests/test_specialists.py",
    "tests/test_smoke_single_ticket.py",
    "tests/test_smoke_multi_intent.py",
    "tests/test_policy_money.py",
    "tests/test_composer_validation.py",
    "tests/test_plan.py",
    "tests/test_decision_gate.py",
    "tests/test_pr4_regressions.py",
    "tests/test_pr4_recheck.py",
    "tests/test_live_model_path.py",
]


def run_demo_scenarios() -> tuple[list[dict], list[str]]:
    """Демо-сценарии на свежей копии синтетики; возвращает сводки и ошибки.

    Денежные сценарии (fresh_db) идут на отдельных копиях базы: их возвраты
    не задевают соседей по пакету (иначе повторный возврат по той же строке
    платежа деградирует до SKIPPED вместо заявки оператору).
    """
    base_db = build_synth_db()
    work_db = base_db.with_name("eval-agents-work.sqlite3")
    if work_db.exists():
        work_db.unlink()
    shutil.copy(base_db, work_db)
    store = Store(work_db)
    summaries: list[dict] = []
    errors: list[str] = []
    scenarios: list[DemoScenario] = collect_scenarios(store.conn)
    try:
        for scenario in scenarios:
            run_store = store
            if scenario.fresh_db:
                scenario_db = work_db.with_name(f"{work_db.stem}-{scenario.name}.sqlite3")
                if scenario_db.exists():
                    scenario_db.unlink()
                shutil.copy(base_db, scenario_db)
                run_store = Store(scenario_db)
            started = time.monotonic()
            try:
                result: DemoResult = asyncio.run(_run_scenario(scenario.name, scenario, run_store))
                ok = result.status in GOOD_STATUSES and result.error is None
                summaries.append(
                    {
                        "scenario": scenario.name,
                        "status": result.status if not result.error else "ERROR",
                        "ok": ok,
                        "ticket_id": result.ticket_id,
                        "operations": [
                            {"kind": op["kind"], "status": op["status"], "amount": op["amount"]}
                            for op in result.money_ops
                        ],
                        "approval_request": result.request["status"] if result.request else None,
                        "seconds": round(time.monotonic() - started, 2),
                        "needs_services": scenario.needs_services,
                    }
                )
                if not ok:
                    errors.append(f"{scenario.name}: {result.status} {result.error or ''}")
            except Exception as exc:  # noqa: BLE001 — раннер собирает все сбои
                summaries.append({"scenario": scenario.name, "status": "CRASH", "ok": False, "error": str(exc)})
                errors.append(f"{scenario.name}: {type(exc).__name__}: {exc}")
            finally:
                if run_store is not store:
                    run_store.close()
    finally:
        store.close()
    return summaries, errors


def run_mechanics_tests() -> dict:
    """Батарея §21 через pytest; краткий вывод, результат — по коду возврата."""
    command = [sys.executable, "-m", "pytest", *MECHANICS_TESTS, "-q", "--no-header"]
    process = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    tail = "\n".join(process.stdout.strip().splitlines()[-3:])
    return {"command": " ".join(command[1:]), "returncode": process.returncode, "tail": tail}


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Прогон механики сценариев §21 и демо-сценариев на заглушках (без ключей LLM)\n")

    demo_summaries, errors = run_demo_scenarios()
    print("Демо-сценарии:")
    for summary in demo_summaries:
        mark = "OK " if summary["ok"] else "FAIL"
        extra = " (живой search_kb)" if summary.get("needs_services") else ""
        print(f"  [{mark}] {summary['scenario']:24s} → {summary['status']}{extra}")
    demo_ok = sum(1 for summary in demo_summaries if summary["ok"])

    print("\nМеханика §21 (pytest):")
    pytest_result = run_mechanics_tests()
    print("  " + pytest_result["tail"].replace("\n", "\n  "))

    summary = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stub_run": True,
        "llm_api_used": False,
        "demo_scenarios": {"total": len(demo_summaries), "ok": demo_ok, "details": demo_summaries},
        "mechanics_tests": pytest_result,
        "errors": errors,
    }
    out_path = RESULTS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_ok = not errors and pytest_result["returncode"] == 0
    pytest_state = "прошёл" if pytest_result["returncode"] == 0 else "упал"
    print(f"\nИтог: демо {demo_ok}/{len(demo_summaries)}, pytest {pytest_state}")
    print(f"Сводка: {out_path.relative_to(REPO_ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
