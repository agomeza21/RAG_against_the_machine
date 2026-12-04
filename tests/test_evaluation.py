import pytest

from src.evaluation import compute_iou, compute_recall_at_k
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)


def make_source(file_path: str, start: int, end: int) -> MinimalSource:
    """Helper to create a MinimalSource span."""
    return MinimalSource(
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
    )


def test_compute_iou_different_files_and_disjoint_spans() -> None:
    """Different files or non-overlapping ranges yield 0.0 IoU."""
    gold = make_source("docs/a.md", 100, 200)
    assert compute_iou(make_source("docs/b.md", 100, 200), gold) == 0.0
    assert compute_iou(make_source("docs/a.md", 0, 100), gold) == 0.0
    assert compute_iou(make_source("docs/a.md", 250, 300), gold) == 0.0


def test_compute_iou_exact_partial_and_strict_threshold() -> None:
    """Verifies exact match, study guide partial overlap, and > 0.05 bound."""
    gold = make_source("docs/a.md", 1000, 1500)
    assert compute_iou(gold, gold) == pytest.approx(1.0)

    # Study guide example (page 13): [900, 1100] vs [1000, 1500] -> 100 / 600
    partial = make_source("docs/a.md", 900, 1100)
    assert compute_iou(partial, gold) == pytest.approx(100 / 600)

    # Boundary case: exact IoU == 0.05 must NOT count (> 0.05 required)
    small_gold = make_source("docs/a.md", 1000, 1100)
    wide_pred = make_source("docs/a.md", 0, 2000)
    assert compute_iou(wide_pred, small_gold) == pytest.approx(0.05)

    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="Boundary question",
                sources=[small_gold],
                answer="Answer",
            )
        ]
    )
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="Boundary question",
                retrieved_sources=[wide_pred],
            )
        ],
        k=1,
    )
    assert compute_recall_at_k(student, dataset, k=1) == 0.0


def test_compute_recall_at_k_multi_source_and_empty_cases() -> None:
    """Computes per-question fractional recall and handles empty datasets."""
    s1 = make_source("docs/a.md", 0, 200)
    s2 = make_source("docs/b.md", 0, 200)
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="Two-source question",
                sources=[s1, s2],
                answer="Combined answer",
            )
        ]
    )
    student = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="Two-source question",
                retrieved_sources=[s1, make_source("docs/other.md", 0, 200)],
            )
        ],
        k=2,
    )
    assert compute_recall_at_k(student, dataset, k=2) == pytest.approx(0.5)
    assert compute_recall_at_k(student, dataset, k=0) == 0.0

    unanswered_only = RagDataset(
        rag_questions=[UnansweredQuestion(question_id="q2", question="No ans")]
    )
    assert compute_recall_at_k(student, unanswered_only, k=2) == 0.0
