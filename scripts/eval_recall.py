import fire
from pathlib import Path
from src.bm25 import BM25Index
from src.models import RagDataset, AnsweredQuestion, MinimalSource, Chunk


def compute_iou(chunk: Chunk, source: MinimalSource) -> float:
    if chunk.file_path != source.file_path:
        return 0.0
    inter_start = max(chunk.first_character_index,
                      source.first_character_index)
    inter_end = min(chunk.last_character_index, source.last_character_index)
    intersection = max(0, inter_end - inter_start)
    if intersection == 0:
        return 0.0
    chunk_len = chunk.last_character_index - chunk.first_character_index
    source_len = source.last_character_index - source.first_character_index
    union = chunk_len + source_len - intersection
    return intersection / union if union > 0 else 0.0


def evaluate(dataset_path:
             str = "data/datasets/AnsweredQuestions/dataset_docs_public.json",
             index_path: str = "data/processed/index.pkl", k: int = 5,
             iou_threshold: float = 0.05) -> None:
    bm25 = BM25Index.load(Path(index_path))
    dataset = RagDataset.model_validate_json(
        Path(dataset_path).read_text(encoding="utf-8")
    )
    questions = [
        q for q in dataset.rag_questions if isinstance(q, AnsweredQuestion)
    ]

    total_sources = 0
    matched_sources = 0
    questions_with_hit = 0

    for q in questions:
        retrieved = bm25.search(q.question, k=k)
        q_hit = False
        for src in q.sources:
            total_sources += 1
            best_iou = max((compute_iou(c, src) for c in retrieved),
                           default=0.0)
            if best_iou >= iou_threshold:
                matched_sources += 1
                q_hit = True
        if q_hit:
            questions_with_hit += 1

    print(f"Dataset: {dataset_path} ({len(questions)} questions)")
    print(f"Question Hit@{k} (IoU >= {iou_threshold}): "
          f"{questions_with_hit}/{len(questions)} "
          f"({100 * questions_with_hit / len(questions):.2f}%)")
    print(f"Source Recall@{k} (IoU >= {iou_threshold}): "
          f"{matched_sources}/{total_sources} "
          f"({100 * matched_sources / total_sources:.2f}%)")


if __name__ == "__main__":
    fire.Fire(evaluate)
