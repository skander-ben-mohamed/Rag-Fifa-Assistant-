"""Benchmark the pipeline on eval/test_questions.json.

    python evaluate.py --mode baseline      # dense retrieval only
    python evaluate.py --mode enhanced      # rewrite + hybrid + rerank
    python evaluate.py --mode both          # run both, then write eval/comparison.md
    python evaluate.py --compare            # rebuild comparison.md from saved results

Metrics
- Hit@k / MRR@k: is a chunk from the expected document in the Top-k, and how high.
- Citation accuracy: does the answer cite the expected document.
- Fact recall: share of expected keywords present in the answer.
- Out-of-scope refusal: unanswerable questions correctly declined.
- False refusals: answerable questions wrongly declined.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    RERANKER_MODEL_NAME,
    TOP_K,
)
from src.pipeline import ask

EVAL_DIR = Path(__file__).resolve().parent / "eval"
TEST_FILE = EVAL_DIR / "test_questions.json"

METRICS = [
    ("hit_rate", "Retrieval Hit@k", "{:.1f}%"),
    ("mrr", "MRR@k", "{:.3f}"),
    ("citation_accuracy", "Citation accuracy", "{:.1f}%"),
    ("fact_recall", "Expected fact recall", "{:.1f}%"),
    ("oos_refusal", "Out-of-scope refusal", "{:.1f}%"),
    ("false_refusals", "False refusals", "{:d}"),
    ("avg_latency_ms", "Avg latency (ms)", "{:.0f}"),
    ("p50_latency_ms", "Median latency (ms)", "{:.0f}"),
]


def _matches(expected: str, source: str) -> bool:
    return expected.lower() in source.lower()


def score_case(case: dict, response: dict) -> dict:
    chunks = response["chunks"]
    answer = response["answer"]
    refused = response["insufficient_info"]
    row = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "rewritten_query": response.get("rewritten_query", case["question"]),
        "is_answerable": case["is_answerable"],
        "expected_source": case.get("expected_source"),
        "retrieved": [f"{c['source']} (p.{c['page']})" for c in chunks],
        "top_scores": {
            "similarity": chunks[0].get("similarity") if chunks else None,
            "rerank": chunks[0].get("rerank_score") if chunks else None,
        },
        "cited": response.get("sources", []),
        "refused": refused,
        "answer": answer,
        "latency_ms": response["timings_ms"]["total"],
        "timings_ms": response["timings_ms"],
    }

    if case["is_answerable"]:
        expected = case["expected_source"]
        rank = next((i for i, c in enumerate(chunks, 1) if _matches(expected, c["source"])), None)
        keywords = case.get("expected_keywords", [])
        row.update({
            "rank": rank,
            "hit": rank is not None,
            "rr": 1.0 / rank if rank else 0.0,
            "cited_expected": any(_matches(expected, s) for s in row["cited"]),
            "fact_recall": (sum(k.lower() in answer.lower() for k in keywords) / len(keywords)) if keywords else 1.0,
        })
    return row


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["is_answerable"]]
    oos = [r for r in rows if not r["is_answerable"]]
    latencies = [r["latency_ms"] for r in rows]

    def pct(values):
        return 100.0 * sum(values) / len(values) if values else 0.0

    return {
        "hit_rate": pct([r["hit"] for r in answerable]),
        "mrr": statistics.mean(r["rr"] for r in answerable) if answerable else 0.0,
        "citation_accuracy": pct([r["cited_expected"] for r in answerable]),
        "fact_recall": pct([r["fact_recall"] for r in answerable]),
        "oos_refusal": pct([r["refused"] for r in oos]),
        "false_refusals": sum(r["refused"] for r in answerable),
        "avg_latency_ms": statistics.mean(latencies) if latencies else 0.0,
        "p50_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "n_answerable": len(answerable),
        "n_out_of_scope": len(oos),
    }


def run(mode: str, top_k: int = TOP_K, pause: float = 1.5) -> dict:
    cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    print(f"\n== {mode} | {len(cases)} questions | top-k={top_k}")

    rows = []
    for case in cases:
        response = ask(case["question"], case.get("history", []),
                       top_k=top_k, mode=mode, use_cache=False)
        row = score_case(case, response)
        rows.append(row)

        if row["is_answerable"]:
            flag = "ok  " if row["hit"] and not row["refused"] else "warn"
            print(f"  {flag} {row['id']}  rank={row['rank']}  recall={row['fact_recall']:.0%}  "
                  f"cited={'y' if row['cited_expected'] else 'n'}  {row['latency_ms']:.0f} ms")
        else:
            flag = "ok  " if row["refused"] else "FAIL"
            print(f"  {flag} {row['id']}  refused={row['refused']}  {row['latency_ms']:.0f} ms")
        time.sleep(pause)   # stay under the Groq free-tier rate limit

    report = {
        "mode": mode,
        "config": {
            "top_k": top_k,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "reranker_model": RERANKER_MODEL_NAME if mode == "enhanced" else None,
            "llm_model": LLM_MODEL_NAME,
        },
        "metrics": summarise(rows),
        "details": rows,
    }
    (EVAL_DIR / f"results_{mode}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (EVAL_DIR / f"results_{mode}.md").write_text(render_report(report), encoding="utf-8")
    print(f"  saved eval/results_{mode}.json and .md")
    return report


def _fmt(key: str, value) -> str:
    fmt = next(f for k, _, f in METRICS if k == key)
    return fmt.format(int(value) if fmt == "{:d}" else value)


def render_report(report: dict) -> str:
    m, k = report["metrics"], report["config"]["top_k"]
    lines = [
        f"# Evaluation - {report['mode']}",
        "",
        f"{m['n_answerable']} answerable questions, {m['n_out_of_scope']} out-of-scope. "
        f"Top-k = {k}, LLM = `{report['config']['llm_model']}`.",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        *[f"| {label.replace('@k', f'@{k}')} | {_fmt(key, m[key])} |" for key, label, _ in METRICS],
        "",
        "| ID | Category | Rank | Cited expected | Recall | Refused | Latency |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: |",
    ]
    for r in report["details"]:
        if r["is_answerable"]:
            lines.append(f"| {r['id']} | {r['category']} | {r['rank'] or '-'} | "
                         f"{'yes' if r['cited_expected'] else 'no'} | {r['fact_recall']:.0%} | "
                         f"{'yes' if r['refused'] else 'no'} | {r['latency_ms']:.0f} ms |")
        else:
            lines.append(f"| {r['id']} | {r['category']} | - | - | - | "
                         f"{'yes' if r['refused'] else '**no**'} | {r['latency_ms']:.0f} ms |")
    return "\n".join(lines) + "\n"


def write_comparison() -> Path:
    reports = {}
    for mode in ("baseline", "enhanced"):
        path = EVAL_DIR / f"results_{mode}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing: run `python evaluate.py --mode {mode}` first")
        reports[mode] = json.loads(path.read_text(encoding="utf-8"))

    base, enh = reports["baseline"]["metrics"], reports["enhanced"]["metrics"]
    k = reports["enhanced"]["config"]["top_k"]
    lines = [
        "# Baseline vs. Enhanced",
        "",
        "- **Baseline**: dense retrieval (all-MiniLM-L6-v2 + ChromaDB), no query rewriting.",
        "- **Enhanced**: conversational query rewriting, dense + BM25 fused with RRF, "
        "cross-encoder reranking (ms-marco-MiniLM-L-6-v2).",
        "",
        "| Metric | Baseline | Enhanced | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key, label, _ in METRICS:
        delta = enh[key] - base[key]
        sign = "+" if delta > 0 else ""
        delta_txt = f"{sign}{delta:.3f}" if key == "mrr" else f"{sign}{delta:.0f}" if "latency" in key or key == "false_refusals" else f"{sign}{delta:.1f} pts"
        lines.append(f"| {label.replace('@k', f'@{k}')} | {_fmt(key, base[key])} | {_fmt(key, enh[key])} | {delta_txt} |")

    out = EVAL_DIR / "comparison.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{out.read_text()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["baseline", "enhanced", "both"], default="both")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--pause", type=float, default=1.5, help="seconds between questions")
    parser.add_argument("--compare", action="store_true", help="only rebuild comparison.md")
    args = parser.parse_args()

    if not args.compare:
        modes = ["baseline", "enhanced"] if args.mode == "both" else [args.mode]
        for mode in modes:
            run(mode, top_k=args.top_k, pause=args.pause)
    if args.compare or args.mode == "both":
        write_comparison()


if __name__ == "__main__":
    main()
