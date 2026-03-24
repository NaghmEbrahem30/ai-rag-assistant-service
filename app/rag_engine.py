from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    doc_id: str
    text: str


class RAGEngine:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = None

    def ingest(self, doc_id: str, content: str, chunk_size: int = 220) -> int:
        new_chunks = self._chunk_text(doc_id, content, chunk_size)
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def ask(self, query: str, top_k: int = 3) -> list[dict[str, str | float]]:
        if not self.chunks:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        best_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in best_indices:
            results.append(
                {
                    "doc_id": self.chunks[idx].doc_id,
                    "text": self.chunks[idx].text,
                    "score": float(scores[idx]),
                }
            )
        return results

    def stats(self) -> dict[str, int]:
        unique_docs = len({c.doc_id for c in self.chunks})
        return {"documents": unique_docs, "chunks": len(self.chunks)}

    def _rebuild_index(self) -> None:
        texts = [c.text for c in self.chunks]
        self._matrix = self.vectorizer.fit_transform(texts)

    def _chunk_text(self, doc_id: str, content: str, chunk_size: int) -> list[Chunk]:
        words = content.split()
        chunks: list[Chunk] = []
        for i in range(0, len(words), chunk_size):
            snippet = " ".join(words[i : i + chunk_size]).strip()
            if snippet:
                chunks.append(Chunk(doc_id=doc_id, text=snippet))
        return chunks
