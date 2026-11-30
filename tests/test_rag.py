from pathlib import Path

from src.config import DATA_DIR
from src.ingest import chunk_text, ingest_directory
from src.rag import RagPipeline, term_coverage, ABSTAIN_MESSAGE
from src.generator import extractive_answer


def test_chunking_keeps_section_and_title():
    text = "# Demo Policy\n\n## 1. Leave\nEmployees get 8 days. They lapse in December.\n\n## 2. Pay\nPaid monthly."
    chunks = chunk_text(text, "demo.txt")
    assert len(chunks) == 2
    assert chunks[0].section == "1. Leave" and "Demo Policy" in chunks[0].text
    assert chunks[1].section == "2. Pay"


def test_long_section_is_split():
    text = "## A\n" + " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = chunk_text(text, "long.txt", max_chars=300)
    assert len(chunks) > 1 and all(len(c.text) < 400 for c in chunks)


def test_all_policy_documents_are_ingested():
    chunks = ingest_directory(DATA_DIR)
    assert len({c.source for c in chunks}) == 10


def test_answerable_question_cites_correct_document():
    rag = RagPipeline(backend="tfidf")
    res = rag.ask("How many days of earned leave can I carry forward?")
    assert not res.abstained
    assert res.evidence[0][0].source == "HR-01_leave_policy.txt"


def test_unanswerable_question_abstains():
    rag = RagPipeline(backend="tfidf")
    res = rag.ask("Do we get ESOPs?")
    assert res.abstained and res.answer == ABSTAIN_MESSAGE


def test_empty_question_is_handled():
    rag = RagPipeline(backend="tfidf")
    assert rag.ask("   ").abstained


def test_coverage_is_low_for_unrelated_terms():
    rag = RagPipeline(backend="tfidf")
    hits = rag.retrieve("Can I bring my dog to the office?")
    assert term_coverage("Can I bring my dog to the office?", hits) < 0.5


def test_extractive_answer_has_citation_marker():
    rag = RagPipeline(backend="tfidf")
    q = "How many casual leave days do I get in a year?"
    assert "[1]" in extractive_answer(q, rag.retrieve(q))
