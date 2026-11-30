"""The RAG pipeline: ingest -> embed -> index -> retrieve -> generate (with abstention)."""
from dataclasses import dataclass, field
from pathlib import Path
import re

from . import config
from .embeddings import get_embedder
from .generator import generate
from .ingest import ingest_directory, chunk_text, load_document
from .vector_store import VectorStore

ABSTAIN_MESSAGE = ("I could not find this in the HR policy documents, so I can't answer it reliably. "
                   "Please contact the HR team directly.")


STOPWORDS = set("""a an the is are was were be do does did can could should would will i me my we our you your
of to for in on at by with from and or what how when where who which why much many long often per each any
get got have has had it its this that there their they them after before about""".split())


def _stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_terms(text):
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def term_coverage(question, hits):
    """Share of the question's content words that occur anywhere in the retrieved passages."""
    q_terms = content_terms(question)
    if not q_terms:
        return 1.0
    evidence_terms = set().union(*(content_terms(c.text) for c, _ in hits)) if hits else set()
    return len(q_terms & evidence_terms) / len(q_terms)


@dataclass
class RagResult:
    question: str
    answer: str
    abstained: bool
    reason: str
    top_score: float
    provider: str
    evidence: list = field(default_factory=list)  # list of (Chunk, score)


class RagPipeline:
    def __init__(self, data_dir=None, backend=None, top_k=None, min_score=None, min_coverage=None):
        self.top_k = top_k or config.TOP_K
        self.chunks = ingest_directory(data_dir or config.DATA_DIR)
        self.embedder = get_embedder(backend or config.EMBEDDING_BACKEND, config.SBERT_MODEL)
        self._build_index()
        default = config.MIN_SCORE_SBERT if self.embedder.name == "sbert" else config.MIN_SCORE_TFIDF
        self.min_score = default if min_score is None else min_score
        self.min_coverage = config.MIN_COVERAGE if min_coverage is None else min_coverage

    def _build_index(self):
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self.store = VectorStore(self.embedder.encode(texts), self.chunks)

    def add_file(self, path):
        """Add one uploaded file (pdf/txt/html) to the knowledge base and rebuild the index."""
        path = Path(path)
        self.chunks.extend(chunk_text(load_document(path), path.name))
        self._build_index()

    def retrieve(self, question, k=None):
        vector = self.embedder.encode([question])[0]
        return self.store.search(vector, k or self.top_k)

    def ask(self, question, provider=None):
        question = question.strip()
        if not question:
            return RagResult(question, "Please type a question.", True, "empty question", 0.0, "none")
        hits = self.retrieve(question)
        top_score = hits[0][1] if hits else 0.0
        if not hits or top_score < self.min_score:
            return RagResult(question, ABSTAIN_MESSAGE, True,
                             f"best score {top_score:.2f} < threshold {self.min_score:.2f}",
                             top_score, "none", hits)
        coverage = term_coverage(question, hits)
        if coverage < self.min_coverage:
            return RagResult(question, ABSTAIN_MESSAGE, True,
                             f"only {coverage:.0%} of question terms found in evidence (< {self.min_coverage:.0%})",
                             top_score, "none", hits)
        answer, used = generate(question, hits, provider)
        if "INSUFFICIENT_EVIDENCE" in answer:
            return RagResult(question, ABSTAIN_MESSAGE, True, "generator reported insufficient evidence",
                             top_score, used, hits)
        return RagResult(question, answer, False, "answered from retrieved evidence", top_score, used, hits)
