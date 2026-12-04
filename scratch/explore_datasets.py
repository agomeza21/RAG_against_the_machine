import os
import re
import json
import fire
import statistics
from typing import Any
from collections import Counter
from pydantic import ValidationError
from src.models import RagDataset, AnsweredQuestion


def validate_dataset_from_file(filepath: str) -> RagDataset | None:
    try:
        with open(filepath, "r", encoding='utf-8') as f:
            raw_data = f.read()

        dataset = RagDataset.model_validate_json(raw_data)
        return dataset
    except FileNotFoundError:
        print(f"Error: Could not find file in {filepath}")
    except ValidationError as e:
        print(f"Validation error in data:\n{e}")
    return None


def analyze_sources_per_question(questions: list[AnsweredQuestion]) -> None:
    counts: list[int] = []
    for q in questions:
        n_sources = len(q.sources)
        counts.append(n_sources)
    print(f"Minimum: {min(counts)}")
    print(f"Maximum: {max(counts)}")
    print(f"Mean: {statistics.mean(counts)}")


def analyze_source_lengths(questions: list[AnsweredQuestion]) -> None:
    lengths: list[int] = []
    for q in questions:
        for source in q.sources:
            length = source.last_character_index - source.first_character_index
            lengths.append(length)
    print(f"Minimum length: {min(lengths)}")
    print(f"Mean length: {statistics.mean(lengths)}")
    print(f"Median length: {statistics.median(lengths)}")
    print(f"Max length: {max(lengths)}")


def analyze_source_extensions(questions: list[AnsweredQuestion]) -> None:
    extensions: list[str] = []
    for q in questions:
        for source in q.sources:
            extension = os.path.splitext(source.file_path)[1]
            extensions.append(extension)
    print(f"Extensions: {Counter(extensions)}")


def analyze_missing_files(questions: list[AnsweredQuestion]) -> None:
    missing_count: int = 0
    for q in questions:
        for source in q.sources:
            if not os.path.exists(source.file_path):
                missing_count += 1
    print(f"Missing files: {missing_count}")


def analyze_ignored_fields(filepath: str) -> None:
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)
    difficulties: list[Any] = []
    valid_flags: list[Any] = []
    for q in raw["rag_questions"]:
        difficulties.append(q.get("difficulty"))
        valid_flags.append(q.get("is_valid"))
    print(f"Difficulties: {Counter(difficulties)}")
    print(f"Is valid: {Counter(valid_flags)}")


def words(text: str) -> set[str]:
    result: set[str] = set()
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for w in tokens:
        if len(w) >= 4:
            result.add(w)
    return result


def analyze_word_overlap(questions: list[AnsweredQuestion]) -> None:
    overlaps: list[float] = []
    for i, q in enumerate(questions):
        if not q.sources:
            continue
        first_source = q.sources[0]
        with open(first_source.file_path, "r", encoding='utf-8') as f:
            text = f.read()
        initial = first_source.first_character_index
        final = first_source.last_character_index
        chunk = text[initial:final]
        if i < 3:
            print(f"\n--- Question {i + 1} ---")
            print(f"Start:   {repr(text[initial:final][-60:])}")
            print(f"Start+1: {repr(text[initial:initial + 60])}")
        q_words = words(q.question)
        chunk_words = words(chunk)
        if len(q_words) == 0:
            continue
        overlaps.append(len(q_words & chunk_words) / len(q_words))
    if not overlaps:
        return
    print(f"Overlaps mean: {statistics.mean(overlaps)}")


def main(path: str) -> None:
    dataset = validate_dataset_from_file(path)
    if dataset is None:
        return
    total_questions = len(dataset.rag_questions)
    answered_questions: list[AnsweredQuestion] = []
    for q in dataset.rag_questions:
        if isinstance(q, AnsweredQuestion):
            answered_questions.append(q)
    if not answered_questions:
        print("Unanswered questions dataset. Try with Answered questions")
        return
    print(f"Total questions: {total_questions}")
    print(f"Questions with answer: {len(answered_questions)}")
    analyze_sources_per_question(answered_questions)
    analyze_source_lengths(answered_questions)
    analyze_source_extensions(answered_questions)
    analyze_missing_files(answered_questions)
    analyze_ignored_fields(path)
    analyze_word_overlap(answered_questions)


if __name__ == "__main__":
    fire.Fire(main)
