import math
import pickle
from tqdm import tqdm
from pathlib import Path
from src.models import Chunk
from collections import Counter
from src.tokenizer import tokenize


STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "into", "is", "it", "its", "of",
    "on", "or", "should", "that", "the", "their", "there", "these", "this",
    "to", "use", "used", "using", "was", "we", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
})


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self.N: int = 0
        self.chunk_lengths: list[int] = []
        self.avgdl: float = 0.0
        self.inverted_index: dict[str, dict[int, int]] = {}

    def build(self, chunks: list[Chunk],
              contexts: list[str] | None = None,
              show_progress: bool = True) -> None:
        if contexts is not None and len(contexts) != len(chunks):
            raise ValueError("contexts must have one entry per chunk")
        self.chunks = chunks
        self.N = len(chunks)
        self.chunk_lengths = []
        self.inverted_index = {}

        iterator = tqdm(chunks, desc="Tokenizing", disable=not show_progress)

        for chunk_id, chunk in enumerate(iterator):
            prefix = contexts[chunk_id] if contexts is not None else ""
            tokens = tokenize(prefix + chunk.text)
            self.chunk_lengths.append(len(tokens))
            counts = Counter(tokens)
            for token, freq in counts.items():
                self.inverted_index.setdefault(token, {})[chunk_id] = freq

        if self.N > 0:
            self.avgdl = sum(self.chunk_lengths) / self.N
        else:
            self.avgdl = 0.0

    def search_with_scores(self, query: str, k: int = 5
                           ) -> list[tuple[Chunk, float]]:
        if k <= 0 or self.N == 0 or self.avgdl == 0:
            return []

        query_tokens = tokenize(query)
        filtered: list[str] = []
        for token in query_tokens:
            if token not in STOPWORDS:
                filtered.append(token)
        if filtered:
            query_tokens = filtered
        if not query_tokens:
            return []

        scores: dict[int, float] = {}
        for token in query_tokens:
            if token not in self.inverted_index:
                continue
            postings = self.inverted_index[token]
            df = len(postings)
            idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))

            for chunk_id, tf in postings.items():
                chunk_len = self.chunk_lengths[chunk_id]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * (chunk_len / self.avgdl))
                score = idf * (numerator / denominator)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + score

        ranked_ids = sorted(scores, key=scores.__getitem__, reverse=True)

        results: list[tuple[Chunk, float]] = []
        for chunk_id in ranked_ids[:k]:
            results.append((self.chunks[chunk_id], scores[chunk_id]))

        return results

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self.search_with_scores(query, k=k)

        results: list[Chunk] = []
        for chunk, _ in scores:
            results.append(chunk)

        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)

        if not isinstance(data, cls):
            raise ValueError("Invalid index file")

        return data
