from src.models import (MinimalSource, StudentSearchResults, RagDataset,
                        AnsweredQuestion)


def compute_iou(pred: MinimalSource, gold: MinimalSource) -> float:
    if pred.file_path != gold.file_path:
        return 0.0

    inter_start = max(pred.first_character_index, gold.first_character_index)
    inter_end = min(pred.last_character_index, gold.last_character_index)
    inter = max(0, inter_end - inter_start)

    if inter == 0:
        return 0.0

    pred_len = pred.last_character_index - pred.first_character_index
    gold_len = gold.last_character_index - gold.first_character_index
    union = pred_len + gold_len - inter

    if union > 0:
        return inter / union
    else:
        return 0.0


def compute_recall_at_k(student_results: StudentSearchResults,
                        dataset: RagDataset, k: int,
                        iou_threshold: float = 0.05) -> float:
    answered: list[AnsweredQuestion] = []
    for q in dataset.rag_questions:
        if isinstance(q, AnsweredQuestion) and q.sources:
            answered.append(q)

    if not answered or k <= 0:
        return 0.0

    preds_by_id: dict[str, list[MinimalSource]] = {}
    for r in student_results.search_results:
        preds_by_id[r.question_id] = r.retrieved_sources

    total_recall = 0.0
    for q in answered:
        candidates = preds_by_id.get(q.question_id, [])[:k]
        found = 0
        for gold in q.sources:
            for pred in candidates:
                if compute_iou(pred, gold) > iou_threshold:
                    found += 1
                    break
        total_recall += found / len(q.sources)
    return total_recall / len(answered)
