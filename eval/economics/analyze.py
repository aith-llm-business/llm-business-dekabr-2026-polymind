"""Расчёт экономики по журналу прогона (чекпоинт 3).

Читает eval/economics/results/journal.jsonl и calls.jsonl, тарифы prices.yaml
и параметры сервера server.yaml. Считает квантили времени и токенов, стоимость
решённой задачи, месячный бюджет по API и своему серверу, строит график.

Запуск из корня репозитория (matplotlib ставится только на время запуска):
    uv run --with matplotlib python eval/economics/analyze.py

Пишет eval/economics/results/report.md и eval/economics/results/cost_vs_load.png.
"""

# ruff: noqa: E501 — длинные строки — тексты отчёта на русском

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
QUANTILES = (50, 90, 95)
BOOTSTRAP = 2000
SEED = 20261228


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def q(values: list[float], p: float) -> float:
    """Квантиль методом linear (Hyndman–Fan, тип 7; numpy по умолчанию)."""
    return float(np.percentile(np.asarray(values, dtype=float), p, method="linear"))


def p95_ci(values: list[float]) -> tuple[float, float]:
    """95% бутстреп-интервал для p95 (перцентильный метод)."""
    rng = np.random.default_rng(SEED)
    arr = np.asarray(values, dtype=float)
    stats = [np.percentile(rng.choice(arr, size=arr.size, replace=True), 95) for _ in range(BOOTSTRAP)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def rub(x: float, digits: int = 2) -> str:
    return f"{x:,.{digits}f}".replace(",", " ")


def main() -> None:
    prices = yaml.safe_load((HERE / "prices.yaml").read_text(encoding="utf-8"))
    server = yaml.safe_load((HERE / "server.yaml").read_text(encoding="utf-8"))
    usd_rub = prices["currency_rate"]["usd_rub"]
    journal = load_jsonl(RESULTS / "journal.jsonl")
    calls = load_jsonl(RESULTS / "calls.jsonl")
    models = [m for m in prices["models"] if any(r["model"] == m for r in journal)]
    # Фактически списано: сумма, которую вернул API (usage.cost), а где её нет — расчёт по тарифу
    billed_by_run: dict[str, float] = {}
    for c in calls:
        billed = c["reported_cost_usd"] if c.get("reported_cost_usd") is not None else c["cost_usd"]
        billed_by_run[c["run_id"]] = billed_by_run.get(c["run_id"], 0.0) + billed

    out: list[str] = ["# Экономика пайплайна: результаты по журналу", ""]
    out += [
        f"Журнал: `results/journal.jsonl` ({len(journal)} запусков), детализация вызовов: `results/calls.jsonl` ({len(calls)} вызовов).",
        f"Тарифы: `prices.yaml` (OpenRouter, {prices['retrieved_at']}), курс {usd_rub} ₽/$ — {prices['currency_rate']['source']}.",
        "Квантили — метод linear (Hyndman–Fan тип 7, `numpy.percentile`); «всего токенов» — сначала вход + выход каждого запуска, затем квантиль.",
        "",
    ]

    # ---------- 1. Квантили по моделям ----------
    stats: dict[str, dict[str, Any]] = {}
    out += ["## 1. Время и токены за запуск", ""]
    for m in models:
        rows = [r for r in journal if r["model"] == m]
        measured = [r for r in rows if r["llm_calls"] > 0 and r["status"] == "ok"]
        errors = [r for r in rows if r["status"] != "ok"]
        metrics = {
            "Время, с": [r["duration_s"] for r in rows],
            "Входные токены": [r["input_tokens"] for r in measured],
            "Выходные токены": [r["output_tokens"] for r in measured],
            "Всего токенов": [r["input_tokens"] + r["output_tokens"] for r in measured],
        }
        n = len(rows)
        lo, hi = p95_ci(metrics["Время, с"])
        out += [
            f"### {m} (`{prices['models'][m]['api_model']}`)",
            "",
            f"Запусков: {n}; с ответом: {len(measured)}; ошибок: {len(errors)}; повторных вызовов: {sum(r['llm_calls'] - 1 for r in rows if r['llm_calls'] > 1)}.",
            "",
            "| Показатель за запуск | p50 | p90 | p95 | среднее |",
            "|---|---|---|---|---|",
        ]
        for name, vals in metrics.items():
            fmt = (lambda v: f"{v:.2f}") if name.startswith("Время") else (lambda v: f"{v:.0f}")
            out.append(
                f"| {name} | {fmt(q(vals, 50))} | {fmt(q(vals, 90))} | {fmt(q(vals, 95))} | {fmt(float(np.mean(vals)))} |"
            )
        out += [
            "",
            f"Надёжность p95 времени: при n = {n} p95 опирается на {max(1, round(n * 0.05))} самых долгих запуска; 95% бутстреп-интервал p95 — {lo:.2f}–{hi:.2f} с.",
            "",
        ]
        if errors:
            out += ["Ошибки:", ""] + [f"- `{r['run_id']}`: {r['error']}" for r in errors] + [""]
        solved = sum(r["solved"] for r in rows)
        tariff_usd = sum(r["cost_usd"] for r in rows)
        cost_usd = sum(billed_by_run.get(r["run_id"], 0.0) for r in rows)
        stats[m] = {
            "tariff_usd": tariff_usd,
            "runs": n,
            "solved": solved,
            "errors": len(errors),
            "cost_usd": cost_usd,
            "cost_rub": cost_usd * usd_rub,
            "per_solved_rub": (cost_usd * usd_rub / solved) if solved else None,
            "p50_s": q(metrics["Время, с"], 50),
            "p95_s": q(metrics["Время, с"], 95),
            "mean_in": float(np.mean(metrics["Входные токены"])) if measured else 0.0,
            "mean_out": float(np.mean(metrics["Выходные токены"])) if measured else 0.0,
            "mean_calls": float(np.mean([r["llm_calls"] for r in rows])),
            "search_p50": q([r["search_s"] for r in rows], 50),
            "reported": sum(r["reported_cost_usd"] or 0 for r in rows)
            if all(r["reported_cost_usd"] is not None for r in rows)
            else None,
        }

    # Пропуски в данных
    gaps = [r for r in journal if r["status"] == "ok" and (r["input_tokens"] == 0 or r["output_tokens"] == 0)]
    out += ["### Пропуски в данных", ""]
    out += [f"- `{r['run_id']}`: нулевые токены в ответе API" for r in gaps] or [
        "- Нет: у всех успешных вызовов API вернул usage."
    ]
    out += [""]

    # ---------- 2. Стоимость решённой задачи ----------
    out += [
        "## 2. Полная стоимость решения задачи",
        "",
        "Стоимость вызова по тарифу = [(вход − кэш) × цена входа + кэш × цена кэша + выход × цена выхода] / 10⁶. «Списано» — сумма, которую вернул API в `usage.cost` (прокси отдаёт её для gpt-oss-20b и gemini-4-hydrogen); где её нет, берётся расчёт по тарифу. Затраты на решённую задачу считаются по «списано». В сумму входят повторные и неудачные вызовы. Платных сервисов, кроме модели, в запуске нет: поиск локальный.",
        "",
        "| Модель | Запусков | Решено | Ошибок | По тарифу, $ | Списано, $ | Списано, ₽ | Затраты на решённую задачу, ₽ | p50 / p95 времени, с |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        s = stats[m]
        per = rub(s["per_solved_rub"], 4) if s["per_solved_rub"] is not None else "нельзя оценить (0 решённых)"
        out.append(
            f"| {m} | {s['runs']} | {s['solved']} ({s['solved'] / s['runs']:.0%}) | {s['errors']} | {s['tariff_usd']:.4f} | {s['cost_usd']:.4f} | {rub(s['cost_rub'], 2)} | {per} | {s['p50_s']:.1f} / {s['p95_s']:.1f} |"
        )
    # Сверка: часть моделей прокси возвращает с фактической суммой вызова (usage.cost)
    checks = []
    for m in models:
        with_cost = [
            c
            for c in calls
            if c["model"] == prices["models"][m]["api_model"] and c.get("reported_cost_usd") is not None
        ]
        if with_cost:
            ours = sum(c["cost_usd"] for c in with_cost)
            theirs = sum(c["reported_cost_usd"] for c in with_cost)
            checks.append(
                f"{m}: {len(with_cost)} вызовов, наш расчёт ${ours:.5f}, API ${theirs:.5f} ({(ours / theirs - 1) * 100:+.1f}%)"
            )
    out += ["", "Сверка расчёта по тарифу с суммой, которую вернул API (`usage.cost`):", ""]
    out += [f"- {line}" for line in checks] or ["- API не вернул сумму ни по одному вызову."]
    no_cost = [m for m in models if not any(m in line for line in checks)]
    if no_cost:
        out += [f"- {', '.join(no_cost)}: API сумму не возвращает, стоимость — только по тарифу."]
    out += [""]

    # Пример расчёта одного запуска по журналу
    example_model = "claude-haiku-5-5" if "claude-haiku-5-5" in models else models[0]
    ex_rows = sorted([r for r in journal if r["model"] == example_model and r["solved"]], key=lambda r: r["cost_usd"])
    if ex_rows:
        ex = ex_rows[len(ex_rows) // 2]
        p = prices["models"][example_model]
        ex_calls = [c for c in calls if c["run_id"] == ex["run_id"]]
        out += [f"### Пример расчёта: `{ex['run_id']}`", ""]
        for c in ex_calls:
            fresh = (c["input_tokens"] or 0) - (c["cached_tokens"] or 0)
            out.append(
                f"- вызов {c['attempt']}: ({fresh} × ${p['input_per_mtok']} + {c['cached_tokens']} × ${p['cache_read_per_mtok']} + {c['output_tokens']} × ${p['output_per_mtok']}) / 10⁶ = ${c['cost_usd']:.6f}"
            )
        out += [
            f"- итого запуск: ${ex['cost_usd']:.6f} × {usd_rub} = {ex['cost_usd'] * usd_rub:.4f} ₽; время {ex['duration_s']:.2f} с (поиск {ex['search_s']:.2f} с)",
            "",
        ]

    # ---------- 3. Месячный бюджет по API ----------
    load = server["load"]
    shared_fixed = server["shared_fixed"]["search_vps_rub_per_month"]
    volumes = {
        k: load[f"tickets_per_day_{k}"] * load["kb_question_share"] * load["days_per_month"]
        for k in ("low", "mid", "high")
    }
    out += [
        "## 3. Месячный бюджет по API",
        "",
        f"Объём: {load['tickets_per_day_low']}–{load['tickets_per_day_high']} обращений в день (чекпоинт 1) × доля вопросов о правилах {load['kb_question_share']:.0%} (разметка dev-набора) × {load['days_per_month']} дней = "
        f"{volumes['low']:.0f}–{volumes['high']:.0f} задач в месяц, расчётное значение {volumes['mid']:.0f}.",
        f"Постоянный платёж при любом способе — машина под поиск (Qdrant + FRIDA): {rub(shared_fixed, 0)} ₽/мес (`server.yaml`).",
        "",
        "| Модель | Переменные затраты на решённую задачу, ₽ | Бюджет в месяц при 1 620 / 2 160 / 2 700 задач, ₽ | Полная стоимость задачи при 2 160, ₽ |",
        "|---|---|---|---|",
    ]
    for m in models:
        c = stats[m]["per_solved_rub"]
        if c is None:
            out.append(f"| {m} | нельзя оценить | — | — |")
            continue
        budgets = [shared_fixed + v * c for v in volumes.values()]
        out.append(
            f"| {m} | {rub(c, 4)} | {' / '.join(rub(b, 0) for b in budgets)} | {rub(budgets[1] / volumes['mid'], 3)} |"
        )
    out += [""]

    # ---------- 4. Свой сервер ----------
    hw = server["hardware"]
    host = server["hosting"]
    mnt = server["maintenance"]
    bench = server["benchmark"]
    amort = (hw["gpu_rub"] + hw["platform_rub"]) / hw["lifetime_months"]
    placement = host["rack_rub_per_month"] / host["rack_kw"] * host["reserved_kw"]
    admin = mnt["admin_hours_per_month"] * mnt["admin_rub_per_hour"]
    server_fixed = amort + placement + admin  # на один сервер, без общего поиска
    oss = "gpt-oss-20b"
    s_oss = stats.get(oss)
    out_tok_per_run = s_oss["mean_out"] if s_oss else bench["output_tokens"]
    in_tok_per_run = s_oss["mean_in"] if s_oss else bench["input_tokens"]
    solved_rate = (s_oss["solved"] / s_oss["runs"]) if s_oss else 1.0
    # Пропускная способность: замер даёт суммарную скорость выхода при 64 запросах;
    # время запроса определяется декодированием, поэтому запусков в секунду =
    # скорость выхода / выходных токенов на запуск (с повторами).
    runs_per_s = bench["total_output_tok_s"] / out_tok_per_run
    runs_peak_hour = runs_per_s * 3600 * load["max_utilization"]
    runs_month_cap = runs_peak_hour / load["peak_hour_share"] * load["days_per_month"]
    solved_cap = runs_month_cap * solved_rate
    per_user_tok_s = bench["total_output_tok_s"] / bench["concurrency"]
    server_latency_peak = (
        (s_oss["search_p50"] if s_oss else 0) + bench["ttft_s_at_concurrency"] + out_tok_per_run / per_user_tok_s
    )
    server_latency_idle = (s_oss["search_p50"] if s_oss else 0) + 0.063 + out_tok_per_run / bench["single_user_tok_s"]
    server_cost_at_cap = server_fixed / solved_cap

    out += [
        "## 4. Свой сервер для gpt-oss-20b",
        "",
        f"Конфигурация: {server['gpu']['name']}, {server['serving']}. Память: веса {server['gpu']['weights_gb']} ГБ из {server['gpu']['vram_gb']} ГБ, под KV-кэш остаётся {rub(server['gpu']['kv_cache_tokens'], 0)} токенов — "
        f"при наших ~{in_tok_per_run:.0f} входных и ~{out_tok_per_run:.0f} выходных токенах на запуск это {server['gpu']['kv_cache_tokens'] / (in_tok_per_run + out_tok_per_run):.0f} одновременных запросов, больше 64 из замера.",
        "",
        "| Статья | ₽ в месяц | Тип | Основание |",
        "|---|---|---|---|",
        f"| Амортизация: GPU {rub(hw['gpu_rub'], 0)} + платформа {rub(hw['platform_rub'], 0)} / {hw['lifetime_months']} мес | {rub(amort, 0)} | постоянные | {hw['gpu_source']}; платформа — допущение |",
        f"| Размещение в ЦОДе с электричеством: {rub(host['rack_rub_per_month'], 0)} ₽ / {host['rack_kw']} кВт × {host['reserved_kw']} кВт | {rub(placement, 0)} | постоянные (платим за резерв мощности) | {host['rack_source']} |",
        f"| Обслуживание: {mnt['admin_hours_per_month']} ч × {rub(mnt['admin_rub_per_hour'], 0)} ₽ | {rub(admin, 0)} | постоянные | допущение |",
        f"| **Итого на сервер** | **{rub(server_fixed, 0)}** | | |",
        f"| Машина под поиск (остаётся и при API) | {rub(shared_fixed, 0)} | постоянные | допущение |",
        "| Зависящие от нагрузки | 0 в пределах мощности; сверх неё — +1 сервер на каждые следующие задачи | ступенчатые | |",
        "",
        f"Мощность: замер {bench['total_output_tok_s']} ток/с выхода при {bench['concurrency']} запросах ({bench['source'].split(' ; ')[0]}), "
        f"у нас {out_tok_per_run:.0f} выходных токенов на запуск (с повторами) → {runs_per_s:.1f} запусков/с. "
        f"Пиковый час — {load['peak_hour_share']:.0%} дневного потока, загрузка не выше {load['max_utilization']:.0%} → "
        f"{rub(runs_peak_hour, 0)} запусков в пиковый час, {rub(runs_month_cap, 0)} запусков в месяц; при доле решённых {solved_rate:.0%} — "
        f"**предел {rub(solved_cap, 0)} решённых задач в месяц на один сервер**.",
        "",
        f"Время ожидания на своём сервере (оценка по замеру): в пик ~{server_latency_peak:.1f} с, без очереди ~{server_latency_idle:.1f} с; по API gpt-oss-20b p50 = {s_oss['p50_s']:.1f} с."
        if s_oss
        else "",
        "",
        f"Стоимость задачи на сервере даже при полной загрузке: {rub(server_fixed, 0)} / {rub(solved_cap, 0)} = {server_cost_at_cap:.4f} ₽.",
        "",
    ]

    # ---------- 5. Точки пересечения и график ----------
    def api_cost(m: str, n: np.ndarray) -> np.ndarray:
        return shared_fixed + n * stats[m]["per_solved_rub"]

    def server_cost(n: np.ndarray) -> np.ndarray:
        return shared_fixed + np.maximum(1, np.ceil(n / solved_cap)) * server_fixed

    out += [
        "## 5. При какой нагрузке выгоден сервер",
        "",
        "| Сравнение | Сервер дешевле, если задач в месяц | Комментарий |",
        "|---|---|---|",
    ]
    crossings: list[tuple[str, float]] = []
    priced = [m for m in models if stats[m]["per_solved_rub"]]
    cheapest = min(priced, key=lambda m: stats[m]["per_solved_rub"]) if priced else None
    for m in dict.fromkeys([oss, cheapest, *priced]):
        if m not in priced:
            continue
        c = stats[m]["per_solved_rub"]
        n_star = server_fixed / c  # для одного сервера
        if n_star <= solved_cap:
            crossings.append((m, n_star))
            note = f"пересечение внутри мощности одного сервера ({rub(n_star, 0)} ≤ {rub(solved_cap, 0)})"
            rng_txt = f"от {rub(n_star, 0)}"
        elif server_cost_at_cap < c:
            k = math.ceil(n_star / solved_cap)
            note = f"одного сервера не хватает: окупается только на {k}+ серверах — проверить по графику"
            rng_txt = f"около {rub(n_star, 0)} и выше (ступенями)"
        else:
            note = f"не окупается ни при какой загрузке: задача на сервере при 100% мощности {server_cost_at_cap:.4f} ₽ > {c:.4f} ₽ по API"
            rng_txt = "нет"
        label = (
            f"сервер vs {m} по API"
            + (" (та же открытая модель)" if m == oss else "")
            + (" (самый дешёвый API)" if m == cheapest and m != oss else "")
        )
        out.append(f"| {label} | {rng_txt} | {note} |")
    out += [""]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        out += ["График не построен: нет matplotlib (`uv run --with matplotlib ...`)."]
    else:
        n_max = max(solved_cap * 3, max(n for _, n in crossings) * 2 if crossings else 0, volumes["high"] * 10)
        n = np.logspace(2, math.log10(n_max), 600)
        fig, ax = plt.subplots(figsize=(11, 6.5))
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, m in enumerate(priced):
            ax.plot(
                n,
                api_cost(m, n),
                color=colors[i % len(colors)],
                label=f"API: {m} ({stats[m]['per_solved_rub']:.4f} ₽/задача)",
            )
        ax.step(
            n,
            server_cost(n),
            where="post",
            color="black",
            lw=2.2,
            label=f"Свой сервер RTX 4090 + gpt-oss-20b ({rub(server_fixed, 0)} ₽/мес на сервер)",
        )
        ax.axvspan(
            volumes["low"],
            volumes["high"],
            color="tab:green",
            alpha=0.15,
            label=f"Ожидаемая нагрузка {volumes['low']:.0f}–{volumes['high']:.0f} задач/мес",
        )
        ax.axvline(
            solved_cap,
            color="tab:red",
            ls="--",
            lw=1.2,
            label=f"Предел мощности 1 сервера ≈ {solved_cap / 1e6:.2f} млн задач/мес",
        )
        for i, (m, n_star) in enumerate(sorted(crossings, key=lambda c: c[1])):
            y = float(api_cost(m, np.array([n_star]))[0])
            ax.plot([n_star], [y], "o", color="tab:red")
            ax.annotate(
                f"пересечение с {m}\n≈ {n_star / 1e6:.2f} млн задач",
                (n_star, y),
                textcoords="offset points",
                xytext=(-170, -45 - 20 * i) if i % 2 == 0 else (25, 35 + 20 * i),
                fontsize=9,
                arrowprops={"arrowstyle": "->"},
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Решённых задач в месяц (лог. шкала)")
        ax.set_ylabel("Полные расходы в месяц, ₽ (лог. шкала)")
        ax.set_title("Расходы в месяц: модели по API и свой сервер (₽, курс ЦБ на 29.12.2026)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(RESULTS / "cost_vs_load.png", dpi=150)
        out += ["![Расходы в месяц](cost_vs_load.png)", ""]

    (RESULTS / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    summary = {
        "models": stats,
        "volumes": volumes,
        "server": {
            "fixed_rub": server_fixed,
            "amortization": amort,
            "placement": placement,
            "admin": admin,
            "runs_per_s": runs_per_s,
            "solved_capacity_month": solved_cap,
            "cost_per_solved_at_capacity": server_cost_at_cap,
            "latency_peak_s": server_latency_peak,
        },
        "crossings": crossings,
        "shared_fixed": shared_fixed,
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8"
    )
    print("\n".join(out))


if __name__ == "__main__":
    main()
