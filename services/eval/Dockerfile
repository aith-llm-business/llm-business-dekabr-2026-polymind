# Заготовка сервиса eval: сейчас — контейнер для прогона метрик поиска,
# позже — eval всего приложения (то же имя сервиса и профиль, см. README).
# Набор и раннер кладёт владелец eval в eval/retrieval/ — монтируется volume'ом.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir "."

CMD ["sh", "-c", "if [ -f eval/retrieval/run_eval.py ]; then python eval/retrieval/run_eval.py; else echo 'eval: нет eval/retrieval/run_eval.py — создайте набор и раннер (см. README, раздел «Оценка качества»)'; fi"]
