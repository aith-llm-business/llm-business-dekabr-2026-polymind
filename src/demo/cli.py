"""CLI-демо мультиагентной системы на заглушках LLM.

Команды:
  list            — список сценариев
  run <name>      — выполнить один сценарий
  all             — выполнить все (сценарии, требующие сервисов, — с пометкой)
  holdout-check   — сводка по разметке held-out без прогона (состав набора)

Ключи LLM не используются: все модели — заглушки stub-* из config/models.yaml.
База собирается из data/synth в artifacts/synth.sqlite3 при первом запуске.
"""

import argparse
import asyncio
import logging
import shutil
import sys
from pathlib import Path

from agents.engine import SupportEngine
from agents.llm_stubs import RoleScript  # noqa: F401 — документирует источник сценариев
from agents.operator_stub import run_with_stub_operator
from db.seed import build_synth_db, default_db_path
from db.store import Store
from demo.scenarios import DemoResult, DemoScenario, DemoStep, collect_scenarios

REPO_ROOT = Path(__file__).resolve().parents[2]


async def _run_scenario(name: str, scenario: DemoScenario, store: Store) -> DemoResult:
    """Выполняет сценарий: шаги диалога на одном тикете, паузы — заглушка оператора.

    Шаг с пустым текстом — продолжение после решения оператора (заглушка
    пишет решение и возобновляет граф сценарием этого шага).
    """
    steps: list[DemoStep] = scenario.prepare(store.conn)
    result = DemoResult(name=name, status="NOT_RUN", ticket_id=None)
    async with SupportEngine(store.db_path, _ckpt_path()) as engine:
        try:
            current = None
            for index, step in enumerate(steps):
                if current is None:
                    current = await engine.start_ticket(_customer_of(store, steps), step.text, scenario=step.scenario)
                elif step.text:
                    current = await engine.respond(current.ticket_id, step.text, scenario=step.scenario)
                else:
                    current = await run_with_stub_operator(
                        engine,
                        current,
                        policy=steps[index - 1].operator_policy or "approve_all",
                        scenario=step.scenario,
                    )
                    result.answers.extend(current.responses)
                    continue
                result.answers.extend(current.responses)
            assert current is not None
            result.status = current.status
            result.ticket_id = current.ticket_id
            result.money_ops = store.get_money_operations(current.ticket_id)
            result.request = store.latest_approval_request(current.ticket_id)
            escalations = list(
                store.conn.execute("SELECT package FROM escalations ORDER BY escalation_id DESC LIMIT 1")
            )
            result.escalation = escalations[0]["package"] if escalations else None
        except Exception as exc:  # noqa: BLE001 — демо печатает честную ошибку
            result.status = "ERROR"
            result.error = f"{type(exc).__name__}: {exc}"
    return result


def _ckpt_path() -> Path:
    path = default_db_path().parent / "checkpoints.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _customer_of(store: Store, steps: list[DemoStep]) -> str:
    """Клиент первого шага: упоминаемый в тексте заказ определяет владельца."""
    text = steps[0].text
    row = store.conn.execute(
        "SELECT o.customer_id FROM orders o WHERE instr(?, o.order_id) > 0 LIMIT 1",
        (text,),
    ).fetchone()
    if row is not None:
        return str(row["customer_id"])
    subscriber = store.conn.execute("SELECT customer_id FROM subscriptions WHERE status = 'active' LIMIT 1").fetchone()
    return str(subscriber["customer_id"]) if subscriber else "cust-000"


def _print_result(result: DemoResult, store: Store) -> None:
    print(f"\n=== {result.name} ===")
    if result.error:
        print(f"  ОШИБКА: {result.error}")
        return
    print(f"  тикет: {result.ticket_id}, исход: {result.status}")
    if result.request is not None:
        print(f"  заявка: {result.request['request_id']} ({result.request['status']})")
    for op in result.money_ops:
        print(f"  операция: {op['kind']} {op['target_id']} → {op['status']} ({op['amount']:.0f} ₽)")
    if result.escalation:
        import json as _json

        package = _json.loads(result.escalation)
        print(f"  уведомление клиенту: {package.get('client_notice', '')}")
    for answer in result.answers:
        preview = answer.replace("\n", "\n  ")
        print(f"  ответ клиенту:\n  {preview[:600]}")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Демо мультиагентной поддержки на заглушках")
    parser.add_argument("command", choices=["list", "run", "all", "holdout-check"], nargs="?", default="list")
    parser.add_argument("name", nargs="?", help="имя сценария для run")
    parser.add_argument("--db", type=Path, default=None, help="путь к SQLite (по умолчанию artifacts/synth.sqlite3)")
    args = parser.parse_args()

    # Демо мутирует базу (претензии, отмены, возвраты), поэтому каждый запуск
    # идёт на свежей копии синтетики: повторный прогон сценария честный.
    base_db = build_synth_db()
    db_path = args.db or base_db.with_name("demo-work.sqlite3")
    if args.db is None:
        if db_path.exists():
            db_path.unlink()
        shutil.copy(base_db, db_path)
    store = Store(db_path)

    if args.command == "holdout-check":
        _print_holdout_summary(store)
        store.close()
        return 0

    scenarios = collect_scenarios(store.conn)
    if args.command == "list" or (args.command == "run" and not args.name):
        print("Сценарии демо:")
        for scenario in scenarios:
            mark = " [нужны сервисы]" if scenario.needs_services else ""
            print(f"  {scenario.name:24s} — {scenario.description}{mark}")
        store.close()
        return 0

    if args.command == "run":
        selected = [s for s in scenarios if s.name == args.name]
        if not selected:
            print(f"Сценарий {args.name!r} не найден; доступно: make demo (список)")
            store.close()
            return 1
    else:
        selected = scenarios

    results = []
    for scenario in selected:
        run_store = store
        if scenario.fresh_db:
            # Денежные мутации сценария не должны задевать соседей по пакету:
            # свежая копия синтетики на этот сценарий (раздел 21).
            scenario_db = db_path.with_name(f"{db_path.stem}-{scenario.name}.sqlite3")
            if scenario_db.exists():
                scenario_db.unlink()
            shutil.copy(base_db, scenario_db)
            run_store = Store(scenario_db)
        try:
            results.append(asyncio.run(_run_scenario(scenario.name, scenario, run_store)))
        finally:
            if run_store is not store:
                run_store.close()

    for result in results:
        _print_result(result, store)
    ok = sum(1 for r in results if r.status in ("RESOLVED", "ESCALATED", "WAITING_CLIENT", "WAITING_APPROVAL"))
    print(f"\nИтог: {ok}/{len(results)} сценариев завершились штатно (полный прогон: make eval-agents)")
    store.close()
    return 0 if ok == len(results) else 1


def _print_holdout_summary(store: Store) -> None:
    """Состав held-out по разметке (раздел 17): без прогона моделей."""
    import json
    from collections import Counter

    path = REPO_ROOT / "data" / "synth" / "tickets_heldout.jsonl"
    tickets = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    outcomes = Counter(ticket["annotation"]["expected_outcome"] for ticket in tickets)
    intents = Counter(intent for ticket in tickets for intent in ticket["annotation"]["intents"])
    print(f"held-out: {len(tickets)} тикетов")
    print("  ожидаемые исходы:", dict(outcomes))
    print("  интенты:", dict(intents))


if __name__ == "__main__":
    sys.exit(main())
