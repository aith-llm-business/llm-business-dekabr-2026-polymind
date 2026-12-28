"""DDL всех таблиц SQLite и представление intent_mix.

Две группы:
- доменные данные (синтетика, data/synth): customers, orders, order_items,
  deliveries, payment_lines, subscriptions, delivery_claims;
- журнал и очереди (раздел 16): router_calls, specialist_reports, llm_calls
  (сквозной журнал вызовов LLM всех узлов), money_operations,
  approval_requests, approval_decisions, escalations, ticket_inbox,
  ticket_outcomes, представление intent_mix.

Схема идемпотентна: CREATE IF NOT EXISTS, применяется при каждом открытии БД.
"""

SCHEMA_SQL = """
-- ============ Доменные данные (синтетика) ============

CREATE TABLE IF NOT EXISTS customers (
    customer_id   TEXT PRIMARY KEY,
    full_name     TEXT NOT NULL,
    email         TEXT NOT NULL,
    phone         TEXT NOT NULL,
    registered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    order_id       TEXT PRIMARY KEY,
    customer_id    TEXT NOT NULL REFERENCES customers(customer_id),
    status         TEXT NOT NULL,          -- created|paid|shipping|delivered|cancelled|returned
    created_at     TEXT NOT NULL,
    delivered_at   TEXT,
    delivery_method TEXT NOT NULL,         -- courier|pickup
    delivery_cost  REAL NOT NULL,
    total_amount   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    item_id  TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders(order_id),
    title    TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    price    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id            TEXT PRIMARY KEY,
    order_id               TEXT NOT NULL REFERENCES orders(order_id),
    carrier                TEXT NOT NULL,
    status                 TEXT NOT NULL,  -- in_transit|delivered|search_opened|lost_confirmed
    deadline               TEXT,
    delivered_at           TEXT,
    carrier_confirmed_lost INTEGER NOT NULL DEFAULT 0
);

-- Строка платежа: товар, доставка или подписка. По ней денежный контур
-- считает доступную сумму («оплачено минус все возвраты и компенсации»).
CREATE TABLE IF NOT EXISTS payment_lines (
    line_id     TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    order_id    TEXT REFERENCES orders(order_id),   -- NULL для подписки
    kind        TEXT NOT NULL,                      -- goods|delivery|subscription
    amount      REAL NOT NULL,
    status      TEXT NOT NULL,                      -- paid|refunded
    paid_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id TEXT PRIMARY KEY,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    status          TEXT NOT NULL,                  -- active|cancelled
    monthly_price   REAL NOT NULL,
    last_charge_at  TEXT,
    last_line_id    TEXT REFERENCES payment_lines(line_id)
);

-- Претензии по доставке (регистрирует OrdersAgent, раздел 6)
CREATE TABLE IF NOT EXISTS delivery_claims (
    claim_id   TEXT PRIMARY KEY,
    ticket_id  TEXT NOT NULL,
    order_id   TEXT NOT NULL REFERENCES orders(order_id),
    kind       TEXT NOT NULL,                       -- lost_parcel|damaged
    status     TEXT NOT NULL,                       -- registered|resolved
    created_at TEXT NOT NULL
);

-- Отмены заказов (регистрирует OrdersAgent; условие допустимости проверяет код инструмента)
CREATE TABLE IF NOT EXISTS order_cancellations (
    cancellation_id TEXT PRIMARY KEY,
    ticket_id       TEXT NOT NULL,
    order_id        TEXT NOT NULL REFERENCES orders(order_id),
    created_at      TEXT NOT NULL
);

-- ============ Журнал и очереди (раздел 16) ============

CREATE TABLE IF NOT EXISTS router_calls (
    call_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT NOT NULL,
    model         TEXT NOT NULL,
    route         TEXT NOT NULL,
    output        TEXT NOT NULL,        -- JSON ClassifyOutput
    valid         INTEGER NOT NULL,
    latency_ms    REAL NOT NULL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS specialist_reports (
    report_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT NOT NULL,
    specialist    TEXT NOT NULL,        -- ORDERS|BILLING|PRODUCT_EXPERT|MONEY_CONTOUR|COMPOSER
    plan_item_id  TEXT NOT NULL,
    status        TEXT NOT NULL,
    output        TEXT NOT NULL,        -- JSON SpecialistReport
    latency_ms    REAL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS money_operations (
    op_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id           TEXT NOT NULL,
    wave                INTEGER,
    kind                TEXT NOT NULL,
    target_id           TEXT NOT NULL,  -- line_id или subscription_id
    retry_key           TEXT NOT NULL UNIQUE,
    amount              REAL NOT NULL,
    verdict_reason      TEXT NOT NULL,  -- NONE|AMOUNT_OVER_LIMIT|PRECONDITION_UNMET|REPEAT_REFUND
    status              TEXT NOT NULL,  -- DONE|AWAITING_APPROVAL|REJECTED_BY_OPERATOR|SKIPPED
    approval_request_id TEXT,
    executed_at         TEXT,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_requests (
    request_id      TEXT PRIMARY KEY,
    ticket_id       TEXT NOT NULL,
    wave            INTEGER NOT NULL,
    dedup_key       TEXT NOT NULL UNIQUE,   -- «тикет:волна», защита от повторной заявки
    operations      TEXT NOT NULL,          -- JSON список операций с суммами
    amounts_total   REAL NOT NULL,
    grounds         TEXT NOT NULL,          -- JSON основания со ссылками на отчёты
    status          TEXT NOT NULL,          -- PENDING|CLAIMED|APPROVED|REJECTED
    claimed_by      TEXT,
    claim_expires_at TEXT,
    created_at      TEXT NOT NULL,
    decided_at      TEXT
);

CREATE TABLE IF NOT EXISTS approval_decisions (
    decision_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id        TEXT NOT NULL REFERENCES approval_requests(request_id),
    decision          TEXT NOT NULL,        -- APPROVE|REJECT|EDIT
    edited_operations TEXT,                 -- JSON правки (при EDIT), иначе NULL
    operator_id       TEXT NOT NULL,
    -- Роля фиксируются сейчас (раздел 12: подтверждения сверхлимитных —
    -- «старший оператор»); проверка роли входит в MVP вместе с аутентификацией
    operator_role     TEXT NOT NULL DEFAULT 'operator',
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS escalations (
    escalation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT NOT NULL,
    package       TEXT NOT NULL,            -- JSON EscalationPackage
    reason        TEXT NOT NULL,
    urgency       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_inbox (
    message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id   TEXT NOT NULL,
    text        TEXT NOT NULL,
    received_at TEXT NOT NULL,
    consumed    INTEGER NOT NULL DEFAULT 0
);

-- Единый журнал вызовов LLM всех узлов: router, специалисты, composer,
-- escalation, curator и LLM-оператор. Предметные журналы (router_calls,
-- specialist_reports) остаются как есть — эта таблица даёт сквозные метрики
-- §17 (число вызовов и токены по узлам) без исключений.
CREATE TABLE IF NOT EXISTS llm_calls (
    call_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id     TEXT NOT NULL,
    node          TEXT NOT NULL,        -- router|specialist:NAME|composer|escalation|curator|operator_senior
    role          TEXT NOT NULL,        -- роль из config/models.yaml
    model         TEXT NOT NULL,        -- имя модели (заглушка или реальная)
    valid         INTEGER NOT NULL,     -- 1 — структурированный выход распознан
    latency_ms    REAL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    error         TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_outcomes (
    outcome_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id    TEXT NOT NULL,
    customer_id  TEXT,                      -- для выборки «последние обращения клиента» (intake)
    outcome      TEXT NOT NULL,             -- RESOLVED|ESCALATED|WAITING_CLIENT|WAITING_APPROVAL
    intents      TEXT NOT NULL,             -- JSON список интентов классификации
    model_calls  INTEGER,
    total_tokens INTEGER,
    duration_ms  REAL,
    created_at   TEXT NOT NULL
);

-- Представление intent_mix (раздел 16): группирует router_calls и
-- ticket_outcomes по интентам — состав потока, доля передач человеку
-- (ESCALATED или WAITING_APPROVAL), число вызовов классификации и доля
-- невалидных выходов (для честности среза).
CREATE VIEW IF NOT EXISTS intent_mix AS
SELECT intent,
       SUM(tickets)          AS tickets,
       SUM(to_human)         AS to_human,
       SUM(classify_calls)   AS classify_calls,
       SUM(invalid_classify) AS invalid_classify
FROM (
    SELECT je.value                                        AS intent,
           COUNT(DISTINCT outcome.ticket_id)               AS tickets,
           SUM(CASE WHEN outcome.outcome IN ('ESCALATED', 'WAITING_APPROVAL')
                    THEN 1 ELSE 0 END)                     AS to_human,
           0                                               AS classify_calls,
           0                                               AS invalid_classify
    FROM ticket_outcomes outcome,
         json_each(outcome.intents) AS je
    GROUP BY je.value
    UNION ALL
    SELECT json_extract(je.value, '$.intent')              AS intent,
           0                                               AS tickets,
           0                                               AS to_human,
           COUNT(*)                                        AS classify_calls,
           SUM(CASE WHEN rc.valid = 0 THEN 1 ELSE 0 END)   AS invalid_classify
    FROM router_calls rc,
         json_each(rc.output, '$.classification.intents') AS je
    GROUP BY 1
)
GROUP BY intent;
"""

INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_money_ops_target ON money_operations(target_id, status);
CREATE INDEX IF NOT EXISTS idx_money_ops_ticket ON money_operations(ticket_id);
CREATE INDEX IF NOT EXISTS idx_requests_ticket  ON approval_requests(ticket_id);
CREATE INDEX IF NOT EXISTS idx_decisions_request ON approval_decisions(request_id);
CREATE INDEX IF NOT EXISTS idx_inbox_ticket     ON ticket_inbox(ticket_id, consumed);
CREATE INDEX IF NOT EXISTS idx_outcomes_ticket  ON ticket_outcomes(ticket_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ticket ON llm_calls(ticket_id);
"""


def format_schema_sql() -> str:
    """Полный DDL: таблицы + индексы одним скриптом для executescript."""
    return SCHEMA_SQL + INDEX_SQL
