"""Build reports/project_report.pdf from the real files in results/.
Usage: python reports/build_report.py --name "Your Name" --roll "Your ID" --college "Your College"
"""
import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
                                Image, KeepTogether)

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "reports" / "figures"


def M(tag):
    return json.loads((RES / f"metrics_{tag}.json").read_text())


def build(name, roll, college, out):
    m1, m2 = M("questions_cov0"), M("questions_cov0.5")
    h1, h2 = M("heldout_cov0"), M("heldout_cov0.5")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=15.5,
                          alignment=TA_JUSTIFY, spaceAfter=7)
    h1s = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceBefore=10, keepWithNext=1,
                         spaceAfter=8, textColor=colors.HexColor("#1b3a6b"))
    h2s = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, spaceBefore=6, keepWithNext=1,
                         spaceAfter=4, textColor=colors.HexColor("#1b3a6b"))
    cap = ParagraphStyle("cap", parent=body, fontSize=9, leading=12, alignment=TA_CENTER,
                         textColor=colors.HexColor("#444444"))
    cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11.5, alignment=0, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=3)

    def P(t): return Paragraph(t, body)
    def B(t): return Paragraph(t, bullet, bulletText="-")

    def table(rows, widths, header=True):
        data = [[Paragraph(str(c), cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6edf8")))
        t.setStyle(TableStyle(style))
        return t

    def fig(file, width_cm, caption):
        from PIL import Image as PILImage
        w, h = PILImage.open(FIG / file).size
        return KeepTogether([Image(str(FIG / file), width=width_cm * cm, height=width_cm * cm * h / w),
                             Paragraph(caption, cap), Spacer(1, 6)])

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(2 * cm, 1.2 * cm, "Enterprise HR Policy Assistant (RAG) - Bleep Education Internship, Week 3")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title="Enterprise HR Policy Assistant (RAG)",
                            author=name)
    s = []

    # 1. Title page
    s += [Spacer(1, 3.5 * cm),
          Paragraph("Enterprise HR Policy Assistant", ParagraphStyle("t", parent=ss["Title"], fontSize=28, leading=34,
                                                                     textColor=colors.HexColor("#1b3a6b"))),
          Paragraph("A Retrieval-Augmented Generation (RAG) System that Answers Employee Questions from Policy Documents "
                    "and Knows When to Say 'I Don't Know'",
                    ParagraphStyle("st", parent=body, fontSize=13, leading=18, alignment=TA_CENTER)),
          Spacer(1, 1.2 * cm),
          Paragraph("Project Report", ParagraphStyle("pr", parent=body, fontSize=15, alignment=TA_CENTER)),
          Paragraph("Bleep Education Internship - Week 3 | Generative AI (RAG) | Problem statement GEN-01",
                    ParagraphStyle("pr2", parent=body, fontSize=11, alignment=TA_CENTER)),
          Spacer(1, 2 * cm),
          table([["Submitted by", name], ["Roll number / ID", roll], ["Institution", college],
                 ["Programme", "Bleep Education - Four-Week Individual Internship"],
                 ["Code repository", "GitHub link to be added in the submission form (repository: hr-policy-rag)"]],
                [4.5 * cm, 11 * cm], header=False),
          PageBreak()]

    # 2. Abstract
    s += [Paragraph("2. Abstract", h1s),
          P("Every company has the same handful of questions that employees keep asking HR: how many leave days do I get, "
            "how long is the notice period, what can I claim when I travel? The answers exist in policy documents, but people "
            "rarely have the patience to search through them. This project builds a small question-answering assistant that "
            "reads a set of HR policy documents, finds the passages that are relevant to a question, and answers using only "
            "those passages, with the source shown next to every answer."),
          P("The system follows the standard retrieval-augmented generation (RAG) design: documents are split into "
            "section-aware chunks, converted into vectors, stored in an index, and searched for every new question. A "
            "separate abstention step checks whether the retrieved evidence is strong enough; if it is not, the assistant "
            "refuses to answer instead of guessing. A Streamlit web page and a command-line tool let a user try the system."),
          P(f"The knowledge base is ten synthetic policy documents for a fictional company. I tested the system on 20 questions "
            f"(15 answerable, 5 not answerable from the documents) and on a further 11 questions kept aside to check how well the "
            f"design generalises. With the lightweight TF-IDF retrieval used in the tests, the correct policy document was found "
            f"in the top three results for every answerable question ({m1['hit@3_pct']:.0f}% on the main set and "
            f"{h1['hit@3_pct']:.0f}% on the held-out set). Deciding when to refuse was the harder part: refusing correctly "
            f"improved from {m1['abstention_accuracy_pct']:.0f}% to {m2['abstention_accuracy_pct']:.0f}% on the main set and from "
            f"{h1['abstention_accuracy_pct']:.0f}% to {h2['abstention_accuracy_pct']:.0f}% on the held-out set after adding a "
            f"term-coverage check, at the cost of one wrongly refused question in the held-out set. The report is open about what "
            f"was not measured: dense (neural) embeddings and answers written by a large language model."),
          Paragraph("<b>Keywords:</b> retrieval-augmented generation, HR policy, question answering, abstention, TF-IDF, citations.", body)]

    # 3. Introduction
    s += [Paragraph("3. Introduction", h1s),
          P("Large language models can write fluent answers, but on their own they do not know a particular company's "
            "policies, and when they do not know, they tend to invent something that sounds right. For HR questions that is "
            "a real problem: a wrong answer about leave or notice periods can cause genuine confusion or disputes."),
          P("Retrieval-augmented generation (Lewis et al., 2020) addresses this by splitting the job in two. First, a "
            "retrieval step searches the company's own documents for passages related to the question. Second, a generation "
            "step writes the answer using only those passages. Because the evidence is visible, a reader can check the answer "
            "against the source, and because the answer is limited to the evidence, the model has much less room to make things up."),
          P("This project applies the idea to HR policies, problem statement GEN-01 of the Bleep Education internship "
            "assignment. I kept the scope realistic for a seven-day minimum viable product: a small knowledge base, a clear "
            "pipeline, an honest evaluation, and a simple interface. The emphasis is on the behaviour the assignment "
            "stresses most, which is that every answer is backed by traceable evidence and that the system abstains when the "
            "evidence does not support an answer.")]

    # 4. Problem statement and objectives
    s += [Paragraph("4. Problem Statement and Objectives", h1s),
          P("<b>Problem statement.</b> Answer employee policy questions using relevant evidence from uploaded documents, "
            "with traceable citations (GEN-01, Enterprise HR Policy Assistant)."),
          P("<b>Objectives.</b> The assignment lists six expected capabilities, and each one became a concrete objective:"),
          B("Ingest documents (PDF, text or HTML) and divide them into manageable chunks."),
          B("Generate embeddings and index the content with a vector store."),
          B("Retrieve the top-k relevant passages for a question."),
          B("Generate answers that are grounded in the retrieved evidence and carry citations."),
          B("Handle questions that cannot be answered from the available documents by abstaining."),
          B("Provide a simple user interface and evaluate on at least 15 questions, including unanswerable ones."),
          Spacer(1, 4),
          P("<b>Out of scope.</b> The assistant gives information from the documents; it does not make HR decisions, does not "
            "see any real employee data, and does not claim that the synthetic policies describe a real organisation.")]

    # 5. Knowledge base
    s += [Paragraph("5. Knowledge-Base Description", h1s),
          P("The assignment allows public or sample employee handbooks and synthetic HR policies. I wrote ten short synthetic "
            "policies for a fictional company, Orbit Labs Pvt. Ltd. Using synthetic text avoids any licensing or privacy "
            "question and lets me know exactly what is, and is not, in the knowledge base, which matters when testing "
            "unanswerable questions. The numbers in the documents (for example 8 casual leave days) are invented for "
            "demonstration and are not real company policy."),
          table([["ID", "Document", "What it covers"],
                 ["HR-01", "Leave Policy", "Casual, earned and sick leave; maternity and paternity leave; holidays; how to apply"],
                 ["HR-02", "Working Hours and Attendance", "Office hours, core hours, late arrivals, comp-off, attendance records"],
                 ["HR-03", "Hybrid and Remote Work", "Office days, work from home, home office allowance, working from another city"],
                 ["HR-04", "Travel and Expense Reimbursement", "Claim deadline, receipts, hotel and meal limits, approval limits"],
                 ["HR-05", "Code of Conduct", "Gifts, conflict of interest, confidentiality, dress code, social media"],
                 ["HR-06", "Grievance and Anti-Harassment", "Internal Committee, complaint timelines, grievance steps"],
                 ["HR-07", "Employee Benefits", "Health and life insurance, provident fund, learning and wellness allowances"],
                 ["HR-08", "Performance Review", "Review cycle, ratings, promotion eligibility, improvement plans, increments"],
                 ["HR-09", "IT and Information Security", "Passwords, personal devices, lost devices, phishing, returning equipment"],
                 ["HR-10", "Resignation and Separation", "Probation, notice periods, buyout, final settlement, exit process"]],
                [1.5 * cm, 5.2 * cm, 8.8 * cm]),
          Spacer(1, 6),
          P(f"After chunking, the ten files become {m1['num_chunks']} chunks, roughly one per policy section. Each document has "
            "numbered sections with short, factual clauses, which is typical of real policy handbooks.")]

    # 6. Tools and architecture
    s += [Paragraph("6. Tools, Technologies and Architecture", h1s),
          table([["Purpose", "Tool", "Notes"],
                 ["Language", "Python 3", "All code is in the src/ folder"],
                 ["Document loading", "pypdf, BeautifulSoup (optional), plain file reading", "PDF, TXT, MD and HTML are supported"],
                 ["Embeddings", "sentence-transformers (all-MiniLM-L6-v2) or scikit-learn TF-IDF",
                  "TF-IDF is the offline fallback and is what the reported tests used"],
                 ["Vector store", "FAISS (optional) or NumPy cosine search", "Same results; FAISS is only faster at scale"],
                 ["Answer generation", "Anthropic API, local Ollama model, or an extractive fallback",
                  "The reported tests used the extractive fallback"],
                 ["Interface", "Streamlit app and a CLI", "Streamlit also lets a user upload extra documents"],
                 ["Testing", "Unit tests plus the evaluation script", "8 unit tests, all passing"]],
                [3.2 * cm, 6.3 * cm, 6 * cm]),
          Spacer(1, 8),
          P("The system has two paths, shown in Figure 1. The indexing path runs once (or whenever documents change): files "
            "are loaded, chunked, embedded and stored. The question path runs for every question: the question is embedded in "
            "the same way, the most similar chunks are fetched, an abstention gate decides whether the evidence is good "
            "enough, and then an answer is produced with citation numbers that point back to the chunks."),
          fig("architecture.png", 15.5, "Figure 1. System architecture: offline indexing path (top) and question-answering path (bottom).")]

    # 7. Methodology
    s += [Paragraph("7. Methodology and Implementation Details", h1s),
          Paragraph("7.1 Ingestion and chunking", h2s),
          P("Each file is read according to its type. The chunker understands the simple heading markers used in the policy "
            "files: a line starting with '# ' is the document title and a line starting with '## ' starts a new section. A "
            "section becomes one chunk, and any section longer than 700 characters is split at sentence boundaries. Every "
            "chunk is prefixed with its document title and section name, so that a short clause such as 'Employees get 8 days' "
            "still carries the context 'Leave Policy | Casual Leave'. Splitting by meaning rather than by a fixed number "
            "of characters keeps a rule and its numbers together."),
          Paragraph("7.2 Embeddings and indexing", h2s),
          P("Each chunk is turned into a normalised vector. The preferred option is a pretrained sentence-embedding model, "
            "which understands paraphrases. When that package is not installed, the code falls back to TF-IDF with word "
            "unigrams and bigrams, which only matches words that actually appear. Because vectors are normalised, a dot product "
            "equals cosine similarity, and the vectors are held in a FAISS index when available or a NumPy matrix otherwise."),
          Paragraph("7.3 Retrieval", h2s),
          P("A question is embedded the same way and the top-k most similar chunks are returned (k = 3 in all tests), each "
            "with its similarity score and its source file and section."),
          Paragraph("7.4 Abstention", h2s),
          P("Refusing at the right time is the part of RAG that is easiest to get wrong, so I built it in two stages."),
          B("<b>Version 1 - score threshold.</b> If the best similarity score is below 0.20 the assistant refuses."),
          B("<b>Version 2 - term coverage.</b> Even with a decent score, the assistant also checks what share of the question's "
            "content words (ignoring common words) appear anywhere in the retrieved passages. If fewer than half do, it refuses. "
            "For example, 'Can I bring my dog to the office?' retrieves remote-work text about the office, but the word 'dog' "
            "appears nowhere."),
          P("Honesty note: version 2 was designed after I saw version 1 make mistakes on the main question set. For that "
            "reason I wrote a second, held-out set of questions before running version 2 on it, and I treat the held-out "
            "numbers as the fairer test. The two thresholds were set by hand, not tuned."),
          Paragraph("7.5 Answer generation", h2s),
          P("Three generators are available. With an LLM (Anthropic API or a local Ollama model) the prompt tells the model to "
            "answer only from numbered passages, cite them as [1], [2], and reply INSUFFICIENT_EVIDENCE if the passages do "
            "not contain the answer; that reply is turned into a refusal. The third option needs no LLM at all: an extractive "
            "generator picks the two sentences from the retrieved passages that share the most words with the question and "
            "attaches the passage numbers. If an LLM call fails, the system quietly falls back to the extractive answer "
            "rather than crashing. All results in this report come from the extractive generator, because no LLM or "
            "internet access was available where the tests were run."),
          Paragraph("7.6 Interface", h2s),
          P("The Streamlit page has a question box, example questions, sliders for top-k and the two thresholds, an upload "
            "button for extra documents, the answer (green) or refusal (amber), and expandable evidence cards showing the "
            "source file, section and score. The CLI prints the same information as text. The Streamlit page was written but "
            "could not be launched in the test environment, so the CLI and the evaluation script are what I actually ran.")]

    # 8. Testing and evaluation
    s += [Paragraph("8. Testing and Evaluation Evidence", h1s),
          Paragraph("8.1 Unit tests", h2s),
          P("Eight small tests check that chunking keeps titles and sections, long sections are split, all ten documents are "
            "ingested, a known question retrieves the right document, an unanswerable question refuses, an empty question is "
            "handled, term coverage is low for unrelated words, and the extractive answer contains a citation marker. All eight "
            "passed."),
          Paragraph("8.2 Question sets", h2s),
          P(f"The assignment asks for at least 15 test questions including some that cannot be answered. I used two sets. The "
            f"<b>main set</b> has {m1['num_questions']} questions ({m1['num_answerable']} answerable, {m1['num_unanswerable']} "
            f"unanswerable). The <b>held-out set</b> has {h1['num_questions']} questions ({h1['num_answerable']} answerable, "
            f"{h1['num_unanswerable']} unanswerable) and deliberately includes 'near-topic' traps, such as asking about "
            f"surrogacy leave when only maternity leave is covered. Each answerable question lists the document that should "
            f"be cited and a key fact that should be present."),
          Paragraph("8.3 Metrics", h2s),
          table([["Metric", "What it means"],
                 ["Source in top-3", "The expected policy document is among the top three retrieved chunks"],
                 ["Fact recall @3", "The expected key fact appears in the text of the top three chunks"],
                 ["Answer contains fact", "The final answer includes the expected key fact"],
                 ["Citation correct", "A passage cited in the answer comes from the expected document"],
                 ["Correct refusals", "Share of unanswerable questions that were refused"],
                 ["False refusals", "Share of answerable questions that were wrongly refused"],
                 ["Answer/refuse correct", "Share of all questions where the answer-or-refuse decision was right"]],
                [4.2 * cm, 11.3 * cm]),
          Spacer(1, 6),
          P("Settings for all runs: TF-IDF embeddings, extractive generator, k = 3, score threshold 0.20, coverage threshold "
            "0.5 (version 2 only). Every number below is produced by the evaluation script and can be re-created from the "
            "files in the results folder.")]

    # 9. Results
    rows = [["Set / version", "Source in top-3", "Answer has fact", "Citation correct", "Correct refusals", "False refusals", "Answer/refuse correct"]]
    for lab, m in [("Main, v1 (score only)", m1), ("Main, v2 (+ coverage)", m2),
                   ("Held-out, v1", h1), ("Held-out, v2", h2)]:
        rows.append([lab, f"{m['hit@3_pct']}%", f"{m['answer_contains_fact_pct']}%", f"{m['citation_correct_pct']}%",
                     f"{m['abstention_accuracy_pct']}%", f"{m['false_abstention_pct']}%", f"{m['overall_decision_accuracy_pct']}%"])
    s += [Paragraph("9. Results and Analysis", h1s),
          table(rows, [3.6 * cm, 1.9 * cm, 2.0 * cm, 2.1 * cm, 2.1 * cm, 1.9 * cm, 2.2 * cm]),
          Paragraph("Table 3. Measured results (percentages of answerable or unanswerable questions as appropriate).", cap),
          Spacer(1, 4),
          fig("metrics.png", 15, "Figure 2. Key metrics for both question sets and both versions."),
          Paragraph("9.1 What worked", h2s),
          P(f"<b>Retrieval was reliable.</b> The correct document was the top result for every answerable question in both sets "
            f"({m1['hit@1_pct']:.0f}% and {h1['hit@1_pct']:.0f}%), and the key fact was in the retrieved text every time "
            f"(fact recall {m1['fact_recall@3_pct']:.0f}% and {h1['fact_recall@3_pct']:.0f}%). This is partly because the "
            f"knowledge base is small and the documents are cleanly organised, so I would not expect the same perfect score on "
            f"a large, messy handbook."),
          P("<b>The coverage check helped.</b> On the main set it moved correct refusals from 60% to 80%, and on the held-out "
            "set from 25% to 75%. Under version 1, three of the four held-out unanswerable questions were answered with "
            "unrelated text. The question about the company's chief executive officer scored 0.34, higher than several "
            "genuinely answerable questions, which shows that a similarity score alone cannot separate 'related to HR' from "
            "'answered in these documents'."),
          fig("scores.png", 12.5, "Figure 3. Top similarity score for each question in the main set. Answerable and unanswerable "
                                  "questions overlap, so no single score threshold separates them."),
          Paragraph("9.2 What did not work", h2s),
          B("<b>A correct question was refused (main set Q04 and held-out H02).</b> 'What are the standard office timings?' "
            "scored 0.198, just under the 0.20 threshold, because the document says 'working hours', not 'timings'. In the "
            "held-out set, 'On which weekdays must I be physically present in the office?' was refused because the document "
            "says 'work from the office' rather than 'present'. These are classic vocabulary-mismatch errors for lexical search."),
          B("<b>Near-topic questions still slipped through.</b> 'What is the leave policy for adopting a child?' (main set) and "
            "'What is the maternity leave policy for surrogacy?' (held-out) were answered with maternity or leave text, because "
            "the words 'leave', 'policy' and 'child/maternity' are all present. Only an understanding of meaning, for example "
            "an LLM judging whether the passage really addresses adoption, can catch these."),
          B("<b>Extractive answers can pick the wrong sentence.</b> In version 1, the question about the weekdays to be in the "
            "office retrieved the right document but the extracted sentences did not contain the actual days, which is why "
            "'answer has fact' (85.7%) is lower than 'source in top-3' (100%) on the held-out set."),
          Paragraph("9.3 How much to trust these numbers", h2s),
          P("The question sets are small: one question is worth 5% of the main set and about 9% of the held-out set, so a "
            "single change can move a percentage a lot. The main-set results for version 2 are optimistic because that version "
            "was designed after seeing the main set's errors. The held-out set is more trustworthy, and there version 2 improved "
            "the overall decision accuracy from 72.7% to 81.8% but also caused one false refusal. I did not measure dense "
            "embeddings or LLM-written answers, so these results say nothing about how those would perform.")]

    # 10. Challenges and limitations
    s += [Paragraph("10. Challenges and Limitations", h1s),
          B("<b>Knowing when to stop.</b> Deciding whether evidence is good enough was the hardest design problem. A score "
            "threshold is easy to build but cannot tell 'similar topic' from 'contains the answer'."),
          B("<b>Offline environment.</b> The tests were run without internet access, so neural embeddings, FAISS, Streamlit and "
            "LLM calls could not be run there. The code for them is written and follows the same interfaces, but it has not "
            "been executed by me, and the dependency versions for those packages are not pinned from a tested environment."),
          B("<b>Synthetic, tidy data.</b> Real policy PDFs have tables, headers, footers and scanned pages that make chunking "
            "much harder. The PDF reader is included but was not stress-tested on real handbooks."),
          B("<b>Small evaluation.</b> Thirty-one questions in total, written by the same person who built the system, "
            "which can unintentionally favour it."),
          B("<b>Hand-set thresholds.</b> The values 0.20 and 0.5 were chosen by judgement. For another embedder they need to "
            "be re-validated, and the dense-model default of 0.35 in the configuration is only a starting guess."),
          B("<b>No access control or versioning.</b> A real HR assistant would need to know which policy version and which "
            "employee group a rule applies to."),
          B("<b>Not advice.</b> The assistant reports what the documents say and is not a substitute for HR or legal advice.")]

    # 11. Conclusion and future scope
    s += [Paragraph("11. Conclusion and Future Scope", h1s),
          P("The project delivers a complete, working RAG pipeline for HR policy questions: ingestion, chunking, embeddings, an "
            "index, top-k retrieval, grounded and cited answers, an abstention gate, a web page and a command line, "
            "plus an evaluation set with unanswerable questions. In the tests I could run, retrieval was strong, and an "
            "evidence-coverage check made the system noticeably better at refusing questions that the documents do not "
            "cover, though it is not perfect and it can refuse a valid question that is worded differently from the document."),
          P("The most valuable lesson was that a RAG system is only as trustworthy as its ability to say 'I don't know', and that "
            "measuring this requires deliberately writing questions that cannot be answered."),
          P("<b>Future work.</b>"),
          B("Run and report the same evaluation with dense embeddings and with an LLM generator, and compare."),
          B("Add a reranker and hybrid keyword-plus-vector search to fix vocabulary mismatches."),
          B("Use an LLM-based check that asks 'do these passages actually answer the question?' before answering."),
          B("Grow the evaluation set, include paraphrased questions, and tune thresholds on a separate validation split."),
          B("Support document versions, effective dates and role-specific policies; add user feedback buttons.")]

    # 12. References
    s += [Paragraph("12. References", h1s),
          B("Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural "
            "Information Processing Systems 33."),
          B("Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019. "
            "Model used: sentence-transformers/all-MiniLM-L6-v2."),
          B("Johnson, J., Douze, M., and Jegou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big "
            "Data (FAISS)."),
          B("Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12 "
            "(TF-IDF vectoriser)."),
          B("Streamlit documentation, pypdf documentation, Anthropic API documentation, Ollama documentation."),
          B("Bleep Education. Internship Project Assignment, problem statement GEN-01 (Enterprise HR Policy Assistant)."),
          B("Knowledge base: ten synthetic HR policy documents written for this project (data/policies/). No external "
            "datasets or pretrained model weights were used in the reported runs.")]

    doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="[Your Name]")
    ap.add_argument("--roll", default="[Your Roll No / ID]")
    ap.add_argument("--college", default="[Your College / University]")
    ap.add_argument("--out", default=str(ROOT / "reports" / "project_report.pdf"))
    a = ap.parse_args()
    build(a.name, a.roll, a.college, Path(a.out))
    print("wrote", a.out)
