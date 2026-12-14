"""Experimentos de recall@5 sobre datasets PUBLICOS (no se entrega)."""
import sys
import time
from pathlib import Path
from src.bm25 import BM25Index
from src.evaluation import compute_recall_at_k
from src.models import (Chunk, MinimalSearchResults, MinimalSource,
                        RagDataset, StudentSearchResults)

INDEX = "data/processed/index.pkl"
DATASETS = {
    "docs": "data/datasets/AnsweredQuestions/dataset_docs_public.json",
    "code": "data/datasets/AnsweredQuestions/dataset_code_public.json",
}


def short_path(file_path: str) -> str:
    parts = file_path.split("/")
    return "/".join(parts[3:]) if file_path.startswith("data/raw/") \
        else file_path


def with_path(chunks: list[Chunk], weight: int) -> list[Chunk]:
    if weight == 0:
        return chunks
    out: list[Chunk] = []
    for c in chunks:
        prefix = (short_path(c.file_path) + "\n") * weight
        out.append(Chunk(file_path=c.file_path,
                         first_character_index=c.first_character_index,
                         last_character_index=c.last_character_index,
                         text=prefix + c.text))
    return out


def recall(index: BM25Index, dataset: RagDataset, k: int = 5) -> float:
    results = []
    for q in dataset.rag_questions:
        srcs = [MinimalSource(file_path=c.file_path,
                              first_character_index=c.first_character_index,
                              last_character_index=c.last_character_index)
                for c in index.search(q.question, k=k)]
        results.append(MinimalSearchResults(question_id=q.question_id,
                                            question=q.question,
                                            retrieved_sources=srcs))
    return compute_recall_at_k(
        StudentSearchResults(search_results=results, k=k), dataset, k)


def main() -> None:
    base = BM25Index.load(Path(INDEX)).chunks
    datasets = {}
    for name, path in DATASETS.items():
        if Path(path).exists():
            datasets[name] = RagDataset.model_validate_json(
                Path(path).read_text(encoding="utf-8"))
    if not datasets:
        sys.exit("No encuentro datasets AnsweredQuestions publicos")

    print(f"{'path_w':>6} {'k1':>4} {'b':>5} | "
          + " ".join(f"{n:>6}" for n in datasets))
    for weight in (0, 1, 2, 3):
        t = time.time()
        idx = BM25Index()
        idx.build(with_path(base, weight), show_progress=False)
        for k1 in (0.9, 1.2, 1.5, 2.0):
            for b in (0.5, 0.75, 0.9):
                idx.k1, idx.b = k1, b
                scores = [recall(idx, ds) for ds in datasets.values()]
                print(f"{weight:>6} {k1:>4} {b:>5} | "
                      + " ".join(f"{s:6.3f}" for s in scores))
        print(f"   (peso {weight}: {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
