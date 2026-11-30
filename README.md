# Enterprise HR Policy Assistant (RAG)

Bleep Education Internship - Week 3, Generative AI (RAG), problem statement **GEN-01**.

## 1. Problem statement and objectives
Employees ask the same HR questions again and again ("How many casual leaves do I get?"). This project answers
such questions **only from the company's policy documents**, shows the evidence it used, and **refuses to answer**
when the documents do not contain the answer.

Objectives: ingest and chunk documents, embed and index them, retrieve relevant passages, generate grounded answers
with citations, abstain on unanswerable questions, and provide a simple UI.

- **Domain:** Human Resources
- **Knowledge base:** 10 synthetic policy documents for a fictional company (Orbit Labs Pvt. Ltd.), in `data/policies/`.
  They were written for this project; the numbers in them are invented.

## 2. Technology stack and architecture
Python, scikit-learn (TF-IDF), sentence-transformers (optional dense embeddings), FAISS (optional, NumPy fallback),
pypdf, Streamlit, optional LLM via the Anthropic API or a local Ollama model.

```
files -> loader + chunking -> embedder -> vector store
question -> embed -> top-k search -> abstention gate (score + term coverage) -> generator -> answer + citations
```
See `reports/figures/architecture.png`.

| Component | File |
|---|---|
| Ingestion (PDF/TXT/HTML) and chunking | `src/ingest.py` |
| Embeddings (SBERT or TF-IDF) | `src/embeddings.py` |
| Vector store (FAISS or NumPy) | `src/vector_store.py` |
| Pipeline, retrieval, abstention | `src/rag.py` |
| Generation (LLM or extractive) | `src/generator.py` |
| Evaluation | `src/evaluate.py`, `eval/*.json` |
| UI / CLI | `app.py`, `src/cli.py` |

## 3. Installation and execution
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then edit if you want an LLM
streamlit run app.py                                   # web UI
python -m src.cli "How many casual leave days do I get?"   # CLI
python -m src.evaluate --tag mine                      # evaluation, writes results/
python reports/make_figures.py && python reports/build_report.py --name "Your Name"   # report PDF
```
Modes:
- **No setup (offline):** `EMBEDDING_BACKEND=tfidf`, `LLM_PROVIDER=none`. Uses TF-IDF and an extractive answer.
- **Dense embeddings:** install `sentence-transformers` (the model is downloaded on first use).
- **LLM answers:** set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`, or `LLM_PROVIDER=ollama`.
  Never commit your `.env` file.

## 4. Evaluation methodology and actual results
- Main set: `eval/questions.json` - 15 answerable + 5 unanswerable questions.
- Held-out set: `eval/heldout_questions.json` - 7 answerable + 4 unanswerable, written **before** the coverage check
  (v2) was run on it, to test generalisation.
- v1 = abstain on low similarity score only. v2 = v1 + "term coverage" check. **v2 was designed after seeing v1's
  mistakes on the main set**, so its main-set numbers are optimistic; the held-out set is the fairer test.

Results measured in this repo (TF-IDF embeddings, extractive generator, top-k = 3, score threshold 0.20, coverage 0.5):

| Set | Version | Source in top-3 | Answer contains fact | Correct refusals | False refusals | Answer/refuse correct |
|---|---|---|---|---|---|---|
| Main (20 q) | v1 | 100% | 93.3% | 60% | 6.7% | 85.0% |
| Main (20 q) | v2 | 100% | 93.3% | 80% | 6.7% | 90.0% |
| Held-out (11 q) | v1 | 100% | 85.7% | 25% | 0% | 72.7% |
| Held-out (11 q) | v2 | 100% | 85.7% | 75% | 14.3% | 81.8% |

Raw per-question outputs are in `results/eval_results_*.csv`; summary numbers in `results/metrics_*.json`.
**Not yet measured:** dense (SBERT) embeddings and real-LLM answers. Run them yourself
(`--backend sbert --provider anthropic`) and report those numbers separately; do not copy the table above for them.

## 5. Limitations and future improvements
- Small question sets (20 and 11) - percentages move a lot with a single question.
- TF-IDF is lexical: it misses paraphrases and cannot tell "near-topic but not covered" questions apart
  (e.g. surrogacy leave, adoption leave were still answered with unrelated maternity text).
- The extractive generator copies sentences; it can pick the wrong one. An LLM should write better answers but must
  be evaluated separately.
- Thresholds (0.20, 0.5) are hand-set; tune them on a validation set for your embedder.
- Future work: dense embeddings + reranker, an LLM-based "is the evidence sufficient?" check, hybrid BM25 search,
  larger evaluation set, document versioning.

## 6. References and acknowledgements
- scikit-learn, sentence-transformers (all-MiniLM-L6-v2), FAISS, Streamlit, pypdf documentation.
- Lewis et al., 2020, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks".
- Task defined by Bleep Education's Internship Project Assignment (GEN-01).
- All policy text is synthetic and written for this project.
