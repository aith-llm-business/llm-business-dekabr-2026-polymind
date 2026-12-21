"""Retrieval eval for the knowledge-base search component (checkpoint 2).

Every question of every testset goes through `search_kb` — the entry point the agent
calls — and, as ablations, through the dense-only (FRIDA) and sparse-only (BM25)
channels. Ranking quality is measured on answerable questions; the "not in the
knowledge base" decision is measured separately: a question counts as refused when
`search_kb` returns nothing or the best dense cosine in the top-K is below the threshold.

Testset format — JSON Lines, one question per line:
  id              unique within the file; files with the same ids are compared pairwise
  category        free-form label, used for per-category breakdowns
  query           the question
  expected_ids    chunk ids ({#...} anchors in data/kb) that must be retrieved; [] if no answer
  pass_rule       all_in_topN | any_in_topN | empty
  acceptable_ids  optional: other chunks that also answer; count for hit@1/MRR, not required
  note            optional free text

Outputs per testset in <out-dir>/<testset stem>/: results.jsonl (per question and mode),
summary.json (metrics + run metadata), report.md (the same report that is printed).
The previous summary.json in that folder is the baseline: a relative drop of more than
5% on a headline metric is reported and makes the run exit with code 1.

Requires running services and a fresh index: `make up && make index`.
Run: `make eval`, `make eval-docker` or `uv run python eval/retrieval/run_eval.py --help`.
"""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from retrieval.embedder import EmbedderClient
from retrieval.kb_search import (
    CHANNEL_LIMIT,
    MIN_ABSOLUTE_SCORE,
    RRF_K,
    Chunk,
    assemble_chunks,
    fuse_rrf,
    load_chunks,
    search_kb,
)
from retrieval.qdrant_store import COLLECTION_NAME, get_client, search_dense, search_sparse
from retrieval.schemas import DEFAULT_TOP_K

EVAL_DIR = Path(__file__).resolve().parent
# Clean questions are the reference; the same ids rewritten in chat style are compared against them.
DEFAULT_TESTSETS = [EVAL_DIR / "testset_clean.jsonl", EVAL_DIR / "testset_dirty_rewritten.jsonl"]
DEFAULT_OUT_DIR = EVAL_DIR / "results"

# The agent receives search_kb's default top_k fragments: the headline metric, recall and
# refusal are measured at this depth. The testset's pass_rule is reported as a separate metric.
K = DEFAULT_TOP_K
HEADLINE = f"pass@{K}"
RECALL = f"recall@{K}"
# Every mode is asked for exactly K results: search_kb selects its top_k by RRF and only then
# reorders them by dense cosine, so a deeper request would show a different top-K than the agent gets.
MRR = f"mrr@{K}"
EMBED_BATCH = 64
THRESHOLD_SWEEP = [round(0.20 + 0.05 * i, 2) for i in range(13)]
# Paired randomization test: Monte Carlo sign flips with a fixed seed, so p-values are reproducible.
PERMUTATIONS = 20_000
PERMUTATION_SEED = 0
# AGENTS.md: stop and discuss if eval degrades by more than 5% against the previous run.
REGRESSION_TOLERANCE = 0.05

RULE_RE = re.compile(r"^(all|any)_in_top(\d+)$")
REQUIRED_FIELDS = {"id", "category", "query", "expected_ids", "pass_rule"}
OPTIONAL_FIELDS = {"acceptable_ids", "note"}

Ranking = list[tuple[str, float]]


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    query: str
    expected_ids: tuple[str, ...]
    acceptable_ids: tuple[str, ...]
    pass_rule: str

    @property
    def answerable(self) -> bool:
        return self.pass_rule != "empty"

    @property
    def rule(self) -> tuple[str, int] | None:
        """('all' | 'any', N) for answerable questions, None for 'empty'."""
        match = RULE_RE.match(self.pass_rule)
        return (match.group(1), int(match.group(2))) if match else None


def load_testset(path: Path, known_ids: set[str]) -> list[Case]:
    cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        where = f"{path.name}:{line_no} ({raw.get('id', '?')})"
        missing, unknown = REQUIRED_FIELDS - raw.keys(), raw.keys() - REQUIRED_FIELDS - OPTIONAL_FIELDS
        if missing or unknown:
            raise ValueError(f"{where}: missing fields {sorted(missing)}, unknown fields {sorted(unknown)}")
        case = Case(
            id=raw["id"],
            category=raw["category"],
            query=raw["query"],
            expected_ids=tuple(raw["expected_ids"]),
            acceptable_ids=tuple(raw.get("acceptable_ids", [])),
            pass_rule=raw["pass_rule"],
        )
        if case.pass_rule != "empty" and not RULE_RE.match(case.pass_rule):
            raise ValueError(f"{where}: pass_rule must be all_in_topN, any_in_topN or empty")
        if case.rule and not 1 <= case.rule[1] <= K:
            raise ValueError(f"{where}: N in pass_rule must be between 1 and {K} (the depth the agent gets)")
        if case.answerable != bool(case.expected_ids):
            raise ValueError(f"{where}: expected_ids must be empty exactly when pass_rule is 'empty'")
        if not case.answerable and case.acceptable_ids:
            raise ValueError(f"{where}: acceptable_ids make no sense for an unanswerable question")
        if set(case.expected_ids) & set(case.acceptable_ids):
            raise ValueError(f"{where}: a chunk cannot be both expected and acceptable")
        unknown_chunks = (set(case.expected_ids) | set(case.acceptable_ids)) - known_ids
        if unknown_chunks:
            raise ValueError(f"{where}: unknown chunk ids {sorted(unknown_chunks)}")
        cases.append(case)
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate case ids")
    return cases


def check_index(chunks: list[Chunk]) -> None:
    """Fail fast if the Qdrant collection does not match data/kb (ids and texts)."""
    expected = {chunk.chunk_id: chunk.text for chunk in chunks}
    client = get_client()
    try:
        points, _ = client.scroll(COLLECTION_NAME, limit=len(expected) + 1, with_payload=["chunk_id", "text"])
    finally:
        client.close()
    indexed = {point.payload["chunk_id"]: point.payload["text"] for point in points}
    if indexed != expected:
        raise SystemExit(
            f"Collection {COLLECTION_NAME!r} is out of sync with data/kb "
            f"({len(indexed)} indexed vs {len(expected)} chunks or changed texts): run `make index`"
        )


def retrieve_hybrid(queries: list[str]) -> list[Ranking]:
    embedder = EmbedderClient()
    try:
        return [
            [(chunk.chunk_id, chunk.score) for chunk in search_kb(query, K, embedder=embedder)] for query in queries
        ]
    finally:
        embedder.close()


def retrieve_hybrid_no_cut(queries: list[str]) -> list[Ranking]:
    """search_kb's fusion without the "not in KB" cut: ranking quality of the fusion alone.

    Repeats search_kb's pipeline from public functions: both channels at CHANNEL_LIMIT depth,
    RRF fusion, dense cosine as score.
    """
    embedder = EmbedderClient()
    qdrant = get_client()
    channel_limit = max(K, CHANNEL_LIMIT)
    try:
        rankings = []
        for start in range(0, len(queries), EMBED_BATCH):
            batch = queries[start : start + EMBED_BATCH]
            dense_vectors = embedder.get_embeddings(batch, "search_query")
            sparse_vectors = embedder.get_sparse_embeddings(batch)
            for dense_vector, sparse_vector in zip(dense_vectors, sparse_vectors, strict=True):
                fused = fuse_rrf(
                    search_dense(dense_vector, channel_limit, client=qdrant),
                    search_sparse(sparse_vector, channel_limit, client=qdrant),
                )
                rankings.append([(chunk.chunk_id, chunk.score) for chunk in assemble_chunks(fused, K)])
        return rankings
    finally:
        embedder.close()
        qdrant.close()


def retrieve_channel(queries: list[str], channel: str) -> list[Ranking]:
    embedder = EmbedderClient()
    qdrant = get_client()
    try:
        rankings = []
        for start in range(0, len(queries), EMBED_BATCH):
            batch = queries[start : start + EMBED_BATCH]
            if channel == "dense":
                vectors, search = embedder.get_embeddings(batch, "search_query"), search_dense
            else:
                vectors, search = embedder.get_sparse_embeddings(batch), search_sparse
            for vector in vectors:
                points = search(vector, K, client=qdrant)
                rankings.append([(point.payload["chunk_id"], point.score) for point in points])
        return rankings
    finally:
        embedder.close()
        qdrant.close()


# mode -> (retrieval function, whether its scores are dense cosines and the refusal threshold applies).
# The first mode is the component under test; the others are compared against it.
MODES: dict[str, tuple[Callable[[list[str]], list[Ranking]], bool]] = {
    "hybrid": (retrieve_hybrid, True),
    "hybrid_no_cut": (retrieve_hybrid_no_cut, True),
    "dense": (lambda queries: retrieve_channel(queries, "dense"), True),
    "bm25": (lambda queries: retrieve_channel(queries, "sparse"), False),
}


def evaluate_case(case: Case, ranking: Ranking, mode: str, threshold: float | None) -> dict:
    ids = [chunk_id for chunk_id, _ in ranking]
    gold_ranks = {gold: ids.index(gold) + 1 if gold in ids else None for gold in case.expected_ids}
    row: dict = {
        "mode": mode,
        "id": case.id,
        "category": case.category,
        "query": case.query,
        "expected_ids": list(case.expected_ids),
        "acceptable_ids": list(case.acceptable_ids),
        "pass_rule": case.pass_rule,
        "retrieved": [{"chunk_id": chunk_id, "score": round(score, 6)} for chunk_id, score in ranking],
        "gold_ranks": gold_ranks,
    }
    if case.answerable:
        quantifier, depth = case.rule
        within = [rank is not None and rank <= depth for rank in gold_ranks.values()]
        row["pass"] = all(within) if quantifier == "all" else any(within)
        row[HEADLINE] = all(rank is not None and rank <= K for rank in gold_ranks.values())
        row[RECALL] = sum(rank is not None and rank <= K for rank in gold_ranks.values()) / len(gold_ranks)
        relevant = set(case.expected_ids) | set(case.acceptable_ids)
        first_relevant = next((i + 1 for i, chunk_id in enumerate(ids) if chunk_id in relevant), None)
        row["hit@1"] = first_relevant == 1
        row["rr"] = 1 / first_relevant if first_relevant else 0.0
    if threshold is not None:
        top_scores = sorted((score for _, score in ranking[:K]), reverse=True)
        top_score = top_scores[0] if top_scores else 0.0
        # An empty result is the component's own refusal; the threshold is applied on top of it.
        refused = not ranking or top_score < threshold
        row["top_score"] = round(top_score, 6)
        # Alternative refusal signal: a flat top of the ranking suggests no chunk really matches.
        row["top_gap"] = round(top_score - (top_scores[1] if len(top_scores) > 1 else 0.0), 6)
        row["refused"] = refused
        row["passed"] = refused if not case.answerable else (not refused and row[HEADLINE])
    return row


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(centre - half, 3), round(centre + half, 3))


def proportion(flags: list[bool]) -> dict:
    k, n = sum(flags), len(flags)
    return {"value": round(k / n, 3) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}


def auroc(answerable: list[float], unanswerable: list[float]) -> float | None:
    """P(signal of a random answerable question > signal of a random unanswerable one), ties count 1/2."""
    if not answerable or not unanswerable:
        return None
    wins = sum((a > u) + 0.5 * (a == u) for a in answerable for u in unanswerable)
    return round(wins / (len(answerable) * len(unanswerable)), 3)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on discordant pairs (equivalent to the exact McNemar test)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return round(min(1.0, 2 * tail), 4)


def randomization_test(diffs: list[float]) -> float:
    """Two-sided paired randomization test on the mean difference (random sign flips)."""
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    rng = random.Random(PERMUTATION_SEED)
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12 for _ in range(PERMUTATIONS)
    )
    return round((extreme + 1) / (PERMUTATIONS + 1), 4)


def compare_paired(base: dict[str, dict], other: dict[str, dict]) -> dict | None:
    """Paired comparison on answerable questions present in both {id: row} maps."""
    shared = sorted(case_id for case_id in base.keys() & other.keys() if HEADLINE in base[case_id])
    if not shared:
        return None
    wins = sum(base[i][HEADLINE] and not other[i][HEADLINE] for i in shared)
    losses = sum(other[i][HEADLINE] and not base[i][HEADLINE] for i in shared)
    rr_diffs = [base[i]["rr"] - other[i]["rr"] for i in shared]
    return {
        "n": len(shared),
        HEADLINE: {"base_only": wins, "other_only": losses, "p_sign_test": sign_test(wins, losses)},
        "mrr": {"mean_diff": round(statistics.mean(rr_diffs), 3), "p_randomization": randomization_test(rr_diffs)},
    }


def refusal_stats(cases: list[Case], rows: list[dict], threshold: float) -> dict:
    refused = [not row["retrieved"] or row["top_score"] < threshold for row in rows]
    return {
        "threshold": threshold,
        "correct_refusal": proportion([r for case, r in zip(cases, refused, strict=True) if not case.answerable]),
        "false_refusal": proportion([r for case, r in zip(cases, refused, strict=True) if case.answerable]),
        "end_to_end_pass": proportion(
            [
                r if not case.answerable else (not r and row[HEADLINE])
                for case, row, r in zip(cases, rows, refused, strict=True)
            ]
        ),
    }


def summarize(cases: list[Case], rows: list[dict], threshold: float | None) -> dict:
    answerable = [row for case, row in zip(cases, rows, strict=True) if case.answerable]
    summary: dict = {}
    if answerable:
        summary |= {
            HEADLINE: proportion([row[HEADLINE] for row in answerable]),
            "pass": proportion([row["pass"] for row in answerable]),
            "hit@1": proportion([row["hit@1"] for row in answerable]),
            f"mean_{RECALL}": round(statistics.mean(row[RECALL] for row in answerable), 3),
            MRR: round(statistics.mean(row["rr"] for row in answerable), 3),
        }
        by_category: dict[str, list[dict]] = defaultdict(list)
        for row in answerable:
            by_category[row["category"]].append(row)
        summary[f"{HEADLINE}_by_category"] = {
            category: proportion([row[HEADLINE] for row in group]) for category, group in sorted(by_category.items())
        }
    if threshold is None:
        return summary

    summary["refusal"] = refusal_stats(cases, rows, threshold)
    summary["refusal_by_category"] = {
        category: proportion([row["refused"] for row in rows if row["category"] == category])
        for category in sorted({case.category for case in cases if not case.answerable})
    }
    summary["threshold_sweep"] = [refusal_stats(cases, rows, t) for t in THRESHOLD_SWEEP]
    signals = {"max_score": "top_score", "score_gap": "top_gap"}
    pos = {
        name: [row[key] for case, row in zip(cases, rows, strict=True) if case.answerable]
        for name, key in signals.items()
    }
    neg = {
        name: [row[key] for case, row in zip(cases, rows, strict=True) if not case.answerable]
        for name, key in signals.items()
    }
    # Threshold-free separability of the refusal signal; 0.5 means no better than chance.
    summary["refusal_auroc"] = {name: auroc(pos[name], neg[name]) for name in signals} | {
        "n_answerable": len(pos["max_score"]),
        "n_unanswerable": len(neg["max_score"]),
    }
    return summary


def headline_metrics(mode_summary: dict) -> dict[str, float]:
    """Metrics checked for regression; missing ones (e.g. no unanswerable questions) are skipped."""
    metrics = {
        HEADLINE: mode_summary.get(HEADLINE, {}).get("value"),
        "pass": mode_summary.get("pass", {}).get("value"),
        "hit@1": mode_summary.get("hit@1", {}).get("value"),
        MRR: mode_summary.get(MRR),
        "correct_refusal": mode_summary.get("refusal", {}).get("correct_refusal", {}).get("value"),
        "end_to_end_pass": mode_summary.get("refusal", {}).get("end_to_end_pass", {}).get("value"),
    }
    return {name: value for name, value in metrics.items() if value is not None}


def compare_to_baseline(baseline: dict, meta: dict, summaries: dict[str, dict]) -> dict:
    """Relative change of headline metrics against the previous run of the same testset."""
    base_meta = baseline.get("meta", {})
    for key in ("testset_sha256", "kb_sha256"):
        if base_meta.get(key) != meta[key]:
            return {"status": f"skipped: {key} changed since the baseline run", "rows": []}
    # K defines the headline metric, refusal depth and end-to-end pass: different K, different metrics.
    if base_meta.get("params", {}).get("K") != meta["params"]["K"]:
        return {"status": "skipped: K changed since the baseline run", "rows": []}
    rows = []
    for mode, mode_summary in summaries.items():
        previous = headline_metrics(baseline.get("summary", {}).get(mode, {}))
        for name, value in headline_metrics(mode_summary).items():
            if name not in previous:
                continue
            before = previous[name]
            drop = (before - value) / before if before > 0 else 0.0
            rows.append(
                {
                    "mode": mode,
                    "metric": name,
                    "baseline": before,
                    "current": value,
                    "regression": drop > REGRESSION_TOLERANCE,
                }
            )
    return {"status": f"compared with run {base_meta.get('run_at')}", "rows": rows}


def fmt(p: dict) -> str:
    return f"{p['value']:.3f} ({p['k']}/{p['n']}, CI95 {p['ci95'][0]:.2f}–{p['ci95'][1]:.2f})"


def render_report(meta: dict, summaries: dict, comparisons: dict, baseline: dict | None, rows: list[dict]) -> str:
    lines = [
        f"# Retrieval eval: {meta['testset']}",
        "",
        f"Run {meta['run_at']}, commit `{meta['git_commit'] or 'unknown (no git in this environment)'}`, "
        f"{meta['n_cases']} questions "
        f"({meta['n_answerable']} answerable), KB {meta['kb_chunks']} chunks, "
        f"threshold {meta['params']['threshold']}, K={K}.",
    ]
    ranked = {mode: s for mode, s in summaries.items() if HEADLINE in s}
    if ranked:
        lines += [
            "",
            f"## Ranking (answerable questions; {HEADLINE} = all expected chunks within the agent's top-{K})",
            "",
            f"| mode | {HEADLINE} | pass (testset rule) | hit@1 | {RECALL} | {MRR} |",
        ]
        lines += ["|---|---|---|---|---|---|"]
        for mode, s in ranked.items():
            lines.append(
                f"| {mode} | {fmt(s[HEADLINE])} | {s['pass']['value']:.3f} | {s['hit@1']['value']:.3f} "
                f"| {s[f'mean_{RECALL}']:.3f} | {s[MRR]:.3f} |"
            )
    if comparisons:
        lines += ["", "## Paired comparison with the component (same questions)", ""]
        lines += [f"| pair | n | {HEADLINE}: only base / only other | sign test p | MRR diff | randomization p |"]
        lines += ["|---|---|---|---|---|---|"]
        for name, c in comparisons.items():
            lines.append(
                f"| {name} | {c['n']} | {c[HEADLINE]['base_only']} / {c[HEADLINE]['other_only']} "
                f"| {c[HEADLINE]['p_sign_test']} | {c['mrr']['mean_diff']:+.3f} | {c['mrr']['p_randomization']} |"
            )
    first = next(iter(summaries.values()))
    if f"{HEADLINE}_by_category" in first:
        lines += ["", f"## {HEADLINE} by category ({next(iter(summaries))})", "", f"| category | {HEADLINE} |"]
        lines += ["|---|---|"]
        lines += [f"| {category} | {fmt(p)} |" for category, p in first[f"{HEADLINE}_by_category"].items()]

    refusal_modes = {mode: s for mode, s in summaries.items() if "refusal" in s}
    if refusal_modes:
        lines += ["", f"## Refusal (empty result or max dense cosine in top-{K} below threshold)", ""]
        lines += ["| mode | correct refusal | false refusal | end-to-end pass | AUROC max score | AUROC gap |"]
        lines += ["|---|---|---|---|---|---|"]
        for mode, s in refusal_modes.items():
            r, a = s["refusal"], s["refusal_auroc"]
            lines.append(
                f"| {mode} | {fmt(r['correct_refusal'])} | {fmt(r['false_refusal'])} | {fmt(r['end_to_end_pass'])} "
                f"| {a['max_score']} | {a['score_gap']} |"
            )
        main_mode, main = next(iter(refusal_modes.items()))
        if main["refusal_by_category"]:
            lines += ["", f"Refused by category ({main_mode}):", "", "| category | refused |", "|---|---|"]
            lines += [f"| {category} | {p['k']}/{p['n']} |" for category, p in main["refusal_by_category"].items()]
        # A mode that already cuts by its own threshold cannot show anything below it in the sweep.
        lines += [
            "",
            "Threshold sweep, cell = correct refusals · false refusals · end-to-end pass:",
            "",
            "| threshold | " + " | ".join(refusal_modes) + " |",
            "|---|" + "---|" * len(refusal_modes),
        ]
        for i, t in enumerate(main["threshold_sweep"]):
            cells = []
            for s in refusal_modes.values():
                point = s["threshold_sweep"][i]
                cr, fr, e2e = point["correct_refusal"], point["false_refusal"], point["end_to_end_pass"]
                cells.append(f"{cr['k']}/{cr['n']} · {fr['k']}/{fr['n']} · {e2e['k']}/{e2e['n']}")
            lines.append(f"| {t['threshold']:.2f} | " + " | ".join(cells) + " |")

    if baseline is not None:
        lines += ["", f"## Against the previous run ({baseline['status']})", ""]
        if baseline["rows"]:
            lines += ["| mode | metric | previous | current | regression |", "|---|---|---|---|---|"]
            lines += [
                f"| {r['mode']} | {r['metric']} | {r['baseline']} | {r['current']} "
                f"| {'YES' if r['regression'] else ''} |"
                for r in baseline["rows"]
            ]

    failures = [row for row in rows if not row.get("passed", row.get(HEADLINE, True))]
    lines += ["", f"## Failures ({rows[0]['mode'] if rows else '-'}): {len(failures)}", ""]
    for row in failures:
        top = ", ".join(f"{r['chunk_id']}:{r['score']:.3f}" for r in row["retrieved"][:K]) or "empty"
        refused = f", refused={row['refused']}" if "refused" in row else ""
        lines.append(f"- `{row['id']}` [{row['category']}] gold ranks {row['gold_ranks']}{refused}")
        lines.append(f"  - {row['query']}")
        lines.append(f"  - top-{K}: {top}")
    return "\n".join(lines) + "\n"


def render_cross_report(reference: str, cross: dict[str, dict[str, dict]]) -> str:
    lines = [f"# Paired comparison of testsets against {reference} (shared ids)", ""]
    lines += [
        f"| testset | mode | n | {HEADLINE}: only reference / only other | sign test p | MRR diff | randomization p |"
    ]
    lines += ["|---|---|---|---|---|---|---|"]
    for name, by_mode in cross.items():
        for mode, c in by_mode.items():
            lines.append(
                f"| {name} | {mode} | {c['n']} | {c[HEADLINE]['base_only']} / {c[HEADLINE]['other_only']} "
                f"| {c[HEADLINE]['p_sign_test']} | {c['mrr']['mean_diff']:+.3f} | {c['mrr']['p_randomization']} |"
            )
    return "\n".join(lines) + "\n"


def git_commit() -> str | None:
    """HEAD commit, with a '-dirty' suffix when the working tree has uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=EVAL_DIR, capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=EVAL_DIR, capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        return f"{head}-dirty" if status else head
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--testset",
        type=Path,
        action="append",
        help=f"testset file, repeatable; the first one is the reference for paired comparisons "
        f"(default: {', '.join(path.name for path in DEFAULT_TESTSETS)})",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--threshold",
        type=float,
        default=MIN_ABSOLUTE_SCORE,
        help="refusal threshold on dense cosine (default: RETRIEVAL_MIN_SCORE)",
    )
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--no-baseline", action="store_true", help="do not compare with the previous run")
    args = parser.parse_args()
    testsets = args.testset or DEFAULT_TESTSETS
    if len({path.stem for path in testsets}) != len(testsets):
        parser.error("testset file names must differ: results are stored per file name")
    modes = [mode for mode in MODES if mode in args.modes]

    chunks = load_chunks()
    known_ids = {chunk.chunk_id for chunk in chunks}
    loaded = [(path, load_testset(path, known_ids)) for path in testsets]
    check_index(chunks)

    embedder = EmbedderClient()
    try:
        health = embedder.health()
    finally:
        embedder.close()
    kb_hash = hashlib.sha256("\n".join(f"{c.chunk_id}\t{c.index_text}" for c in chunks).encode()).hexdigest()

    rows_by_set: dict[str, dict[str, dict[str, dict]]] = {}
    regression = False
    for path, cases in loaded:
        queries = [case.query for case in cases]
        rows_by_mode = {}
        for mode in modes:
            retrieve, cosine = MODES[mode]
            threshold = args.threshold if cosine else None
            rankings = retrieve(queries)
            rows_by_mode[mode] = [
                evaluate_case(case, ranking, mode, threshold) for case, ranking in zip(cases, rankings, strict=True)
            ]
        summaries = {
            mode: summarize(cases, rows, args.threshold if MODES[mode][1] else None)
            for mode, rows in rows_by_mode.items()
        }
        base_mode = modes[0]
        comparisons = {
            f"{base_mode} vs {mode}": comparison
            for mode in modes[1:]
            if (
                comparison := compare_paired(
                    {row["id"]: row for row in rows_by_mode[base_mode]}, {row["id"]: row for row in rows_by_mode[mode]}
                )
            )
        }
        meta = {
            "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "testset": path.name,
            "testset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n_cases": len(cases),
            "n_answerable": sum(case.answerable for case in cases),
            "kb_chunks": len(chunks),
            "kb_sha256": kb_hash,
            "collection": COLLECTION_NAME,
            "embedder": {key: health.get(key) for key in ("model", "sparse_model", "device")},
            "params": {
                "K": K,
                "channel_limit": CHANNEL_LIMIT,
                "rrf_k": RRF_K,
                "threshold": args.threshold,
                "modes": modes,
            },
        }

        out = args.out_dir / path.stem
        summary_path = out / "summary.json"
        baseline = None
        if not args.no_baseline and summary_path.exists():
            baseline = compare_to_baseline(json.loads(summary_path.read_text(encoding="utf-8")), meta, summaries)
            regression |= any(row["regression"] for row in baseline["rows"])

        out.mkdir(parents=True, exist_ok=True)
        with (out / "results.jsonl").open("w", encoding="utf-8") as f:
            for rows in rows_by_mode.values():
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary_path.write_text(
            json.dumps(
                {"meta": meta, "summary": summaries, "comparisons": comparisons, "baseline": baseline},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        report = render_report(meta, summaries, comparisons, baseline, rows_by_mode[base_mode])
        (out / "report.md").write_text(report, encoding="utf-8")
        print(report)
        rows_by_set[path.stem] = {mode: {row["id"]: row for row in rows} for mode, rows in rows_by_mode.items()}

    if len(loaded) > 1:
        reference = loaded[0][0].stem
        cross = {}
        for path, _ in loaded[1:]:
            by_mode = {
                mode: comparison
                for mode in modes
                if (comparison := compare_paired(rows_by_set[reference][mode], rows_by_set[path.stem][mode]))
            }
            if by_mode:
                cross[path.stem] = by_mode
        if cross:
            cross_report = render_cross_report(reference, cross)
            (args.out_dir / "cross_testset.md").write_text(cross_report, encoding="utf-8")
            print(cross_report)

    print(f"Results: {args.out_dir}")
    if regression:
        print(f"Regression: a headline metric dropped by more than {REGRESSION_TOLERANCE:.0%} against the previous run")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
