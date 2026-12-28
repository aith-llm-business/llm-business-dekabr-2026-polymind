# Сервис эмбеддингов: единый образ для FRIDA (EMBEDDING_DEVICE=cpu|cuda).
# Для cuda нужен базовый образ с CUDA и nvidia-container-toolkit на хосте —
# сейчас собираем CPU-вариант, переменная device делает переключение
# возможным без правки кода.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/cache \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Сначала манифест зависимостей: слой с torch/transformers кэшируется,
# пока pyproject не изменился. torch ставим CPU-сборкой: дефолтный wheel
# с linux тянет CUDA-библиотеки (~2.5 ГБ), которые в CPU-образе мертвы.
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[embedder]"

COPY services/embedder/app.py ./app.py

EXPOSE 8100
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8100"]
