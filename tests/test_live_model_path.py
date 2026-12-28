"""Живой путь моделей без ключей: ChatOpenAI против локального сервера с
OpenAI-совместимым API. Заглушки этот путь не проверяют."""

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agents.config import ModelSpec, load_config
from agents.engine import SupportEngine
from tests.test_ask_client import ask_client_output


@pytest.fixture()
def serve_api(monkeypatch):
    """Поднимает сервер; answer(тело запроса) → имя функции и её аргументы."""
    requests: list[dict] = []
    answers: list[Callable[[dict], tuple[str, dict]]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            name, arguments = answers[-1](body)
            function = {"name": name, "arguments": json.dumps(arguments)}
            message = {"role": "assistant", "content": None}
            message["tool_calls"] = [{"id": "c1", "type": "function", "function": function}]
            reply = {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")

    def start(answer: Callable[[dict], tuple[str, dict]]) -> list[dict]:
        answers.append(answer)
        return requests

    yield start
    server.shutdown()
    server.server_close()


async def test_router_on_real_client_with_fallback(store, tmp_path, monkeypatch, serve_api):
    """Роутер получает ответ через настоящий клиент; журнал видит каждый
    вызов — отвергнутые попытки и фолбэк с его именем модели."""

    def answer(body: dict) -> tuple[str, dict]:
        """m-main отвечает без обязательного вопроса, m-fallback — верно."""
        output = ask_client_output("Какой заказ?" if body["model"] == "m-fallback" else "")
        return "ClassifyOutput", output.model_dump(mode="json")

    requests = serve_api(answer)
    cfg = load_config()
    cfg.models["router_classify"] = ModelSpec(model="m-main", fallback="m-fallback")
    monkeypatch.setattr("agents.router.load_config", lambda: cfg)
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        result = await engine.start_ticket("cust-anna", "Что-то с заказом")

    assert (result.status, result.last_response) == ("WAITING_CLIENT", "Какой заказ?")
    calls = [(row["model"], row["valid"]) for row in store.get_llm_calls(result.ticket_id)]
    assert calls == [("m-main", 0)] * 3 + [("m-fallback", 1)]
    assert store.ticket_llm_stats(result.ticket_id) == (4, 4 * 1050)
    assert not any(request["tools"][0]["function"].get("strict") for request in requests)


FULL_CONFIG = """
models:
  router_classify: {model: m-router}
  specialist: {model: m-specialist}
  composer: {model: m-composer}
  curator: {model: m-curator}
  escalation: {model: m-escalation}
"""


def scripted_output(body: dict, *, escalate: bool) -> tuple[str, dict]:
    """Ответ модели по набору инструментов запроса: сначала доменный вызов, затем отчёт."""
    tools = {tool["function"]["name"] for tool in body["tools"]}
    point = {"text": "Возврат оформлен", "source": "t"}
    if "ClassifyOutput" in tools:
        intents = [{"intent": "ORDER_RETURN", "entities": {"order_id": "ord-1001"}, "brief": "вернуть товар"}]
        classification = {"intents": intents, "urgency": "LOW", "sentiment": "NEUTRAL"}
        route = "ESCALATE" if escalate else "EXECUTE_PLAN"
        return "ClassifyOutput", {"classification": classification, "route": route, "question": None, "reason": "r"}
    if "SpecialistResult" in tools:
        billing = "preview_money_operation" in tools
        if not any(message["role"] == "tool" for message in body["messages"]):
            args = {"kind": "REFUND_DELIVERY", "target_id": "pl-1001-delivery"}
            return ("preview_money_operation", args) if billing else ("get_order", {"order_id": "ord-1001"})
        action = {"kind": "REFUND_GOODS", "target_id": "pl-1001-small", "amount": "2000", "status": "PROPOSED"}
        report = {"plan_item_id": "p1", "status": "RESOLVED", "actions": [action] if billing else []}
        report |= {"client_points": [point], "policy_refs": []}
        report |= dict.fromkeys(("failure_kind", "clarification_question", "suggested_intent", "new_intent"))
        return "SpecialistResult", {"reports": [report]}
    if "ComposedResponse" in tools:
        section = {"plan_item_id": "p1", "text": "Вернули 2 000 ₽ за товар."}
        return "ComposedResponse", {"mode": "FINAL", "intro": "Готово.", "sections": [section], "outro": "Спасибо."}
    if "EscalationPackage" in tools:
        package = {"summary": "s", "actions_done": [], "open_questions": [], "client_notice": "Передали оператору."}
        return "EscalationPackage", package | {"reason": "ROUTER_DECISION", "urgency": "LOW"}
    return "CuratorOutput", {"facts": [{"text": "Возвращал товар", "category": "CONTEXT"}]}


@pytest.mark.parametrize("escalate", [False, True])
async def test_whole_graph_on_real_client(store, tmp_path, monkeypatch, serve_api, escalate):
    """Все узлы графа через настоящий клиент: возврат исполнен, каждый вызов в журнале."""
    store.conn.execute(
        "INSERT INTO payment_lines (line_id, customer_id, order_id, kind, amount, status, paid_at)"
        " VALUES ('pl-1001-small', 'cust-anna', 'ord-1001', 'goods', 2000, 'paid', '2026-12-01T10:00:00')"
    )
    config = tmp_path / "models.yaml"
    config.write_text(FULL_CONFIG)
    monkeypatch.setattr("agents.config._default_config_path", lambda: config)
    requests = serve_api(lambda body: scripted_output(body, escalate=escalate))
    async with SupportEngine(tmp_path / "synth.db", tmp_path / "ckpt.db") as engine:
        result = await engine.start_ticket("cust-anna", "Верните деньги за заказ ord-1001")

    calls = store.get_llm_calls(result.ticket_id)
    nodes = [row["node"] for row in calls]
    if escalate:
        assert (result.status, result.last_response) == ("ESCALATED", "Передали оператору.")
        assert nodes == ["router", "escalation", "curator"]
    else:
        assert result.status == "RESOLVED"
        assert "Вернули 2 000 ₽" in result.last_response
        assert nodes == ["router", *["specialist:ORDERS"] * 2, *["specialist:BILLING"] * 2, "composer", "curator"]
        assert [(op["kind"], op["status"]) for op in store.get_money_operations(result.ticket_id)] == [
            ("REFUND_GOODS", "DONE")
        ]
    assert len(requests) == len(calls)
    assert all(row["valid"] == 1 and row["input_tokens"] == 1000 for row in calls)
