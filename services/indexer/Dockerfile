# Индексатор: разовый прогон под профилем indexing.
# data/kb монтируется volume'ом — правка статей не требует пересборки образа.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir "."

COPY services/indexer/main.py ./indexer_main.py

CMD ["python", "indexer_main.py"]
