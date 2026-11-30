"""Create the figures used in the report from the real result files in results/."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333"))

    ax.text(0.1, 4.35, "Offline indexing pipeline", fontsize=9, weight="bold")
    box(0.1, 3.2, 1.7, 0.9, "HR policy files\n(PDF / TXT / HTML)", "#dbe9fb")
    box(2.3, 3.2, 1.7, 0.9, "Loader +\nsection-aware\nchunking", "#e3f4e1")
    box(4.5, 3.2, 1.7, 0.9, "Embedder\n(SBERT or TF-IDF)", "#e3f4e1")
    box(6.7, 3.2, 1.7, 0.9, "Vector store\n(FAISS or NumPy)", "#fdf0d5")
    arrow(1.85, 3.65, 2.25, 3.65); arrow(4.05, 3.65, 4.45, 3.65); arrow(6.25, 3.65, 6.65, 3.65)

    ax.text(0.1, 2.55, "Question answering pipeline", fontsize=9, weight="bold")
    box(0.1, 1.2, 1.5, 0.9, "User question\n(Streamlit / CLI)", "#dbe9fb")
    box(2.0, 1.2, 1.5, 0.9, "Embed question\n+ top-k search", "#e3f4e1")
    box(3.9, 1.2, 1.7, 0.9, "Abstention gate\nscore + term\ncoverage", "#fde2e2")
    box(6.0, 1.2, 1.7, 0.9, "Answer generator\n(LLM or\nextractive)", "#e3f4e1")
    box(8.1, 1.2, 1.7, 0.9, "Answer with\ncitations and\nevidence", "#dbe9fb")
    for x1, x2 in [(1.65, 1.95), (3.55, 3.85), (5.65, 5.95), (7.75, 8.05)]:
        arrow(x1, 1.65, x2, 1.65)
    arrow(7.55, 3.15, 2.75, 2.15)  # vector store feeds retrieval
    ax.text(5.2, 2.7, "retrieved chunks", fontsize=8, style="italic")
    box(3.9, 0.1, 1.7, 0.7, "Refusal message\n('not in the documents')", "#fde2e2")
    arrow(4.75, 1.15, 4.75, 0.85)
    ax.text(5.0, 0.95, "weak evidence", fontsize=7.5, style="italic")
    fig.savefig(OUT / "architecture.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def metrics_bars():
    sets = [("Main set, v1\n(score only)", "questions_cov0"), ("Main set, v2\n(+ coverage)", "questions_cov0.5"),
            ("Held-out, v1\n(score only)", "heldout_cov0"), ("Held-out, v2\n(+ coverage)", "heldout_cov0.5")]
    keys = [("hit@3_pct", "Source in top-3"), ("answer_contains_fact_pct", "Answer has fact"),
            ("abstention_accuracy_pct", "Correct refusals"), ("overall_decision_accuracy_pct", "Answer/refuse correct")]
    data = {lab: json.loads((RES / f"metrics_{tag}.json").read_text()) for lab, tag in sets}
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.2
    for i, (k, name) in enumerate(keys):
        ax.bar([j + (i - 1.5) * width for j in range(len(sets))], [data[l][k] for l, _ in sets], width, label=name)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for l, _ in sets], fontsize=8)
    ax.set_ylabel("Percent"); ax.set_ylim(0, 110); ax.legend(fontsize=8, ncol=2, loc="lower left"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Evaluation metrics (TF-IDF embeddings, extractive generator)", fontsize=10)
    fig.savefig(OUT / "metrics.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def score_scatter():
    rows = list(csv.DictReader(open(RES / "eval_results_questions_cov0.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for flag, color, lab in [("True", "#2a9d8f", "Answerable"), ("False", "#e76f51", "Unanswerable")]:
        pts = [(r["id"], float(r["top_score"])) for r in rows if r["answerable"] == flag]
        ax.scatter([int(p[0][1:]) for p in pts], [p[1] for p in pts], c=color, label=lab, s=40)
    ax.axhline(0.20, ls="--", c="grey"); ax.text(0.5, 0.21, "score threshold 0.20", fontsize=7.5, color="grey")
    ax.set_xlabel("Question number"); ax.set_ylabel("Top retrieval score"); ax.legend(fontsize=8)
    ax.set_title("Top similarity score per question (main set)", fontsize=10); ax.grid(alpha=0.3)
    fig.savefig(OUT / "scores.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    architecture(); metrics_bars(); score_scatter(); print("figures written to", OUT)
