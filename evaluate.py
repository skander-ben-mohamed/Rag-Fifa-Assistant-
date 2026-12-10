import json
import time
from pathlib import Path
from src.config import TOP_K, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL_NAME, LLM_MODEL_NAME
from src.step6_retriever import retrieve_chunks
from src.step7_prompt_builder import build_messages
from src.step8_generator import generate_answer

EVAL_DIR = Path(__file__).resolve().parent / "eval"
TEST_FILE = EVAL_DIR / "test_questions.json"


def evaluate_pipeline(tag: str = "baseline", top_k: int = TOP_K) -> None:
    """Run automated RAG evaluation and save JSON + Markdown reports."""
    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Benchmark file not found: {TEST_FILE}")

    test_cases = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    results = []

    answerable_total = 0
    hits_at_k = 0
    reciprocal_ranks = []
    fact_recalls = []
    false_refusals = 0

    oos_total = 0
    oos_correct = 0
    latencies_ms = []

    print(f"Running evaluation [{tag}] on {len(test_cases)} questions (Top-k={top_k})...\n")

    for item in test_cases:
        qid = item["id"]
        question = item["question"]
        is_answerable = item["is_answerable"]
        expected_source = item.get("expected_source")
        expected_keywords = item.get("expected_keywords", [])

        t0 = time.perf_counter()
        chunks = retrieve_chunks(question, top_k=top_k)
        messages = build_messages(question, chunks)
        response = generate_answer(messages, chunks)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies_ms.append(elapsed_ms)

        answer = response["answer"]
        insufficient = response["insufficient_info"]
        retrieved_sources = [f"{c['source']} (p.{c['page']})" for c in chunks]

        if is_answerable:
            answerable_total += 1

            # 1. Retrieval Hit@k and Reciprocal Rank
            rank_found = None
            if expected_source:
                for idx, ch in enumerate(chunks, start=1):
                    if expected_source.lower() in ch["source"].lower():
                        rank_found = idx
                        break

            hit = 1 if rank_found is not None else 0
            rr = (1.0 / rank_found) if rank_found is not None else 0.0
            hits_at_k += hit
            reciprocal_ranks.append(rr)

            # 2. Expected Fact Keyword Recall
            if expected_keywords:
                matched = sum(1 for kw in expected_keywords if kw.lower() in answer.lower())
                kw_recall = round(matched / len(expected_keywords), 2)
            else:
                kw_recall = 1.0
            fact_recalls.append(kw_recall)

            if insufficient:
                false_refusals += 1

            status = "PASS" if (hit == 1 and not insufficient and kw_recall >= 0.5) else "WARN"
            print(
                f"[{status}] {qid} | Hit@{top_k}={hit} (RR={rr:.2f}) | "
                f"FactRecall={kw_recall:.0%} | {elapsed_ms}ms"
            )
        else:
            oos_total += 1
            if insufficient:
                oos_correct += 1
                status = "PASS"
            else:
                status = "FAIL (Hallucinated)"
            print(f"[{status}] {qid} | Out-of-Scope Refusal={insufficient} | {elapsed_ms}ms")

        results.append({
            "id": qid,
            "category": item["category"],
            "question": question,
            "is_answerable": is_answerable,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "top_similarity": chunks[0]["similarity"] if chunks else 0.0,
            "insufficient_info": insufficient,
            "answer": answer,
            "latency_ms": elapsed_ms,
        })

        # Polite pause to stay well under Groq's 30 requests/minute free-tier limit
        time.sleep(1.5)

    # --- Aggregate Metrics ---
    hit_rate = (hits_at_k / answerable_total * 100) if answerable_total else 0.0
    mrr = (sum(reciprocal_ranks) / answerable_total) if answerable_total else 0.0
    avg_fact_recall = (sum(fact_recalls) / answerable_total * 100) if answerable_total else 0.0
    fallback_acc = (oos_correct / oos_total * 100) if oos_total else 0.0
    avg_latency = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    summary = {
        "pipeline_tag": tag,
        "config": {
            "top_k": top_k,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": EMBEDDING_MODEL_NAME,
            "llm_model": LLM_MODEL_NAME,
        },
        "metrics": {
            f"hit_rate_at_{top_k}_pct": round(hit_rate, 1),
            f"mrr_at_{top_k}": round(mrr, 3),
            "avg_fact_recall_pct": round(avg_fact_recall, 1),
            "false_refusals": false_refusals,
            "out_of_scope_fallback_pct": round(fallback_acc, 1),
            "avg_latency_ms": round(avg_latency, 1),
        },
        "details": results,
    }

    json_out = EVAL_DIR / f"results_{tag}.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export clean Markdown report for Fiche-Réponse & README.md
    md_lines = [
        f"# RAG Evaluation Report ({tag})",
        "",
        "## Summary Metrics",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Retrieval Hit Rate@{top_k}** | {hit_rate:.1f}% ({hits_at_k}/{answerable_total}) |",
        f"| **Mean Reciprocal Rank (MRR@{top_k})** | {mrr:.3f} |",
        f"| **Expected Fact Recall** | {avg_fact_recall:.1f}% |",
        f"| **Out-of-Scope Fallback Accuracy** | {fallback_acc:.1f}% ({oos_correct}/{oos_total}) |",
        f"| **False Refusals** | {false_refusals} |",
        f"| **Average End-to-End Latency** | {avg_latency:.1f} ms |",
        "",
        "## Per-Question Results",
        "| ID | Category | Question | Expected | Top Retrieved | Refused? | Latency |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in results:
        top_src = r["retrieved_sources"][0] if r["retrieved_sources"] else "None"
        exp = r["expected_source"] or "N/A (Out-of-scope)"
        q_short = r["question"][:55] + ("..." if len(r["question"]) > 55 else "")
        md_lines.append(
            f"| {r['id']} | {r['category']} | {q_short} | {exp} | {top_src} | "
            f"{'Yes' if r['insufficient_info'] else 'No'} | {r['latency_ms']} ms |"
        )

    md_out = EVAL_DIR / f"results_{tag}.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for k, v in summary["metrics"].items():
        print(f"  {k}: {v}")
    print(f"\nSaved detailed report to:\n  - {json_out}\n  - {md_out}")


if __name__ == "__main__":
    evaluate_pipeline(tag="baseline")