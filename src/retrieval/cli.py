"""CLI ядра поиска: smoke-проверка компонента и генерация tool-схемы.

Команды:
  search       — поиск по базе знаний (выдача с оценками)
  tool-result  — выдача в том виде, в каком её увидит модель как результат инструмента
  list-chunks  — все фрагменты базы: id, статья, раздел (сверка с эталонами)
  tool-schema  — JSON-схема инструмента search_kb (--write — обновить файл)

Все команды читают конфиг из env (EMBEDDER_URL, QDRANT_URL, KB_DIR).
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from retrieval.embedder import EmbedderError
from retrieval.kb_search import format_context, load_chunks, search_kb
from retrieval.schemas import DEFAULT_TOP_K
from retrieval.tool_schema import build_tool_schema

SCHEMA_PATH = Path(__file__).resolve().parent / "tool_schema.json"


def cmd_search(args: argparse.Namespace) -> int:
    chunks = search_kb(args.query, args.top_k)
    if args.json:
        print(json.dumps([chunk.model_dump() for chunk in chunks], ensure_ascii=False, indent=2))
        return 0
    if not chunks:
        # Пустая выдача — честный отказ «нет в базе»: лучший фрагмент пула ниже порога.
        print("Ничего не найдено: лучший dense-косинус пула ниже порога «нет в базе» (RETRIEVAL_MIN_SCORE).")
        return 0
    for i, chunk in enumerate(chunks, start=1):
        print(f"{i}. [{chunk.score:.4f}] {chunk.article_title} — {chunk.heading}")
        print(f"   id: {chunk.chunk_id}  источник: data/kb/{chunk.source_file}")
        print(f"   {chunk.text}")
        print()
    return 0


def cmd_tool_result(args: argparse.Namespace) -> int:
    """Сухой прогон: что вернёт инструмент агенту, без LLM в цикле."""
    chunks = search_kb(args.query, args.top_k)
    print(format_context(chunks))
    return 0


def cmd_list_chunks(_: argparse.Namespace) -> int:
    chunks = load_chunks()
    print(f"Фрагментов: {len(chunks)}\n")
    for chunk in chunks:
        print(f"{chunk.chunk_id:<32} {chunk.article_title} — {chunk.heading}")
    return 0


def cmd_tool_schema(args: argparse.Namespace) -> int:
    schema = json.dumps(build_tool_schema(), ensure_ascii=False, indent=2)
    if args.write:
        SCHEMA_PATH.write_text(schema + "\n", encoding="utf-8")
        print(f"Схема записана: {SCHEMA_PATH}")
    else:
        print(schema)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="retrieval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    search = sub.add_parser("search", help="поиск по базе знаний")
    search.add_argument("query", help="поисковый запрос")
    search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    search.add_argument("--json", action="store_true", help="выдача в JSON (для скриптов и eval)")
    search.set_defaults(func=cmd_search)

    tool_result = sub.add_parser("tool-result", help="выдача как результат инструмента для модели")
    tool_result.add_argument("query", help="поисковый запрос")
    tool_result.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    tool_result.set_defaults(func=cmd_tool_result)

    list_chunks = sub.add_parser("list-chunks", help="список фрагментов базы знаний")
    list_chunks.set_defaults(func=cmd_list_chunks)

    tool_schema = sub.add_parser("tool-schema", help="JSON-схема инструмента search_kb")
    tool_schema.add_argument("--write", action="store_true", help="записать src/retrieval/tool_schema.json")
    tool_schema.set_defaults(func=cmd_tool_schema)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except EmbedderError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        print("Подсказка: поднимите сервисы командой `make up` и выполните индексацию `make index`.", file=sys.stderr)
        return 1
    except ValidationError as exc:
        # pydantic-контракт search_kb (та же модель, что в tool-схеме): например, --top-k 0.
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first["loc"])
        print(f"Ошибка валидации ({loc}): {first['msg']}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
