"""Embedding backends. SBERT (dense) is preferred; TF-IDF (lexical) is an offline fallback."""
import numpy as np


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                          stop_words="english", lowercase=True)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts):
        matrix = self.vectorizer.transform(texts).toarray().astype("float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


class SbertEmbedder:
    name = "sbert"

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):  # nothing to fit for a pretrained model
        return self

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True,
                                            show_progress_bar=False), dtype="float32")


def get_embedder(backend: str, sbert_model: str):
    """Return an embedder. 'auto' tries SBERT and falls back to TF-IDF if it is not installed."""
    if backend in ("auto", "sbert"):
        try:
            return SbertEmbedder(sbert_model)
        except Exception as exc:
            if backend == "sbert":
                raise
            print(f"[info] sentence-transformers unavailable ({type(exc).__name__}); using TF-IDF.")
    return TfidfEmbedder()
