"""Small vector store: FAISS when installed, otherwise exact cosine search with NumPy."""
import json
from pathlib import Path
import numpy as np

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


class VectorStore:
    def __init__(self, vectors=None, chunks=None):
        self.chunks = chunks or []
        self.vectors = vectors
        self.index = None
        if vectors is not None and faiss is not None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product == cosine (normalised)
            self.index.add(vectors)

    def search(self, query_vector, k):
        query_vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        k = min(k, len(self.chunks))
        if self.index is not None:
            scores, ids = self.index.search(query_vector, k)
            scores, ids = scores[0], ids[0]
        else:
            sims = (self.vectors @ query_vector.T).ravel()
            ids = np.argsort(-sims)[:k]
            scores = sims[ids]
        return [(self.chunks[i], float(s)) for i, s in zip(ids, scores)]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8")
