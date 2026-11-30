"""Evaluate the pipeline on eval/questions.json and write results/ files.

Usage: python -m src.evaluate [--backend tfidf|sbert] [--provider none|anthropic|ollama]
Metrics (all computed from real runs, nothing is hard-coded):
  hit@1 / hit@3        expected source document appears in the top-1 / top-3 retrieved chunks
  fact_recall@3        the expected fact string appears in the text of the top-3 chunks
  answer_contains_fact the generated answer contains the expected fact string
  citation_correct     a chunk cited in the answer ([n]) comes from the expected source document
  abstention_accuracy  unanswerable questions that were correctly refused
  false_abstention     answerable questions that were wrongly refused
"""
import argparse
import csv
import json
import re
from pathlib import Path

from . import config
from .rag import RagPipeline

QUESTIONS = config.ROOT / "eval" / "questions.json"


def cited_sources(answer, evidence):
    nums = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return {evidence[n - 1][0].source for n in nums if 1 <= n <= len(evidence)}


def run(backend=None, provider=None, min_score=None, min_coverage=None, questions_file=QUESTIONS):
    rag = RagPipeline(backend=backend, min_score=min_score, min_coverage=min_coverage)
    questions = json.loads(Path(questions_file).read_text(encoding="utf-8"))
    rows = []
    for q in questions:
        res = rag.ask(q["question"], provider=provider)
        hits = res.evidence
        row = {"id": q["id"], "question": q["question"], "answerable": q["answerable"],
               "expected_source": q["expected_source"], "abstained": res.abstained,
               "top_score": round(res.top_score, 3), "top_source": hits[0][0].source if hits else "",
               "answer": res.answer.replace("\n", " ")}
        if q["answerable"]:
            srcs = [c.source for c, _ in hits]
            row["hit@1"] = srcs[:1] == [q["expected_source"]]
            row["hit@3"] = q["expected_source"] in srcs[:3]
            row["fact_recall@3"] = any(q["expected_fact"].lower() in c.text.lower() for c, _ in hits[:3])
            row["answer_contains_fact"] = (not res.abstained) and q["expected_fact"].lower() in res.answer.lower()
            row["citation_correct"] = (not res.abstained) and q["expected_source"] in cited_sources(res.answer, hits)
        rows.append(row)

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    pct = lambda xs: round(100 * sum(xs) / len(xs), 1) if xs else None
    metrics = {
        "embedding_backend": rag.embedder.name, "generator": res.provider if not res.abstained else provider or config.LLM_PROVIDER,
        "num_chunks": len(rag.chunks), "top_k": rag.top_k, "min_score": rag.min_score, "min_coverage": rag.min_coverage,
        "num_questions": len(rows), "num_answerable": len(ans), "num_unanswerable": len(unans),
        "hit@1_pct": pct([r["hit@1"] for r in ans]), "hit@3_pct": pct([r["hit@3"] for r in ans]),
        "fact_recall@3_pct": pct([r["fact_recall@3"] for r in ans]),
        "answer_contains_fact_pct": pct([r["answer_contains_fact"] for r in ans]),
        "citation_correct_pct": pct([r["citation_correct"] for r in ans]),
        "abstention_accuracy_pct": pct([r["abstained"] for r in unans]),
        "false_abstention_pct": pct([r["abstained"] for r in ans]),
        "overall_decision_accuracy_pct": pct([(not r["abstained"]) if r["answerable"] else r["abstained"] for r in rows]),
        "mean_top_score_answerable": round(sum(r["top_score"] for r in ans) / len(ans), 3),
        "mean_top_score_unanswerable": round(sum(r["top_score"] for r in unans) / len(unans), 3),
    }
    return rows, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--min-coverage", type=float, default=None)
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rows, metrics = run(a.backend, a.provider, a.min_score, a.min_coverage, a.questions)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    suffix = f"_{a.tag}" if a.tag else ""
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(config.RESULTS_DIR / f"eval_results{suffix}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    (config.RESULTS_DIR / f"metrics{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("\nMisses:")
    for r in rows:
        bad = (r["answerable"] and (r["abstained"] or not r["hit@3"] or not r["answer_contains_fact"])) or \
              (not r["answerable"] and not r["abstained"])
        if bad:
            print(f" {r['id']} abstained={r['abstained']} score={r['top_score']} top={r['top_source']} | {r['question']}")


if __name__ == "__main__":
    main()
