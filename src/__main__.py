import os
import sys
import fire
import pickle
from tqdm import tqdm
from pathlib import Path
from src.bm25 import BM25Index
from src.chunking import chunk_file
from pydantic import ValidationError
from src.context import build_contexts
from src.generator import AnswerGenerator
from src.evaluation import compute_recall_at_k
from src.models import (Chunk, RagDataset, MinimalSearchResults,
                        MinimalSource, StudentSearchResults, AnsweredQuestion,
                        MinimalAnswer, StudentSearchResultsAndAnswer)


def index(max_chunk_size: int = 2000, raw_dir: str = "data/raw",
          index_path: str = "data/processed/index.pkl") -> None:
    if max_chunk_size <= 0:
        print(f"Error: max_chunk_size must be positive, "
              f"got {max_chunk_size}", file=sys.stderr)
        return

    raw_path = Path(raw_dir)
    if not raw_path.exists() or not raw_path.is_dir():
        print(f"Error: raw directory '{raw_dir}' does not exist.",
              file=sys.stderr)
        return

    files: list[Path] = []
    for p in raw_path.rglob("*"):
        if p.is_file() and p.suffix in {".md", ".py", ".txt"}:
            files.append(p)
    files.sort()

    if not files:
        print(f"Error: no indexable files (.md, .py, .txt) found in "
              f"'{raw_dir}'.", file=sys.stderr)
        return

    chunks: list[Chunk] = []
    contexts: list[str] = []
    for path in tqdm(files, desc="Chunking"):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        file_path_str = Path(os.path.relpath(path)).as_posix()
        file_chunks = chunk_file(text, file_path_str, max_chunk_size)
        chunks.extend(file_chunks)
        contexts.extend(build_contexts(
            file_path_str, text,
            [c.first_character_index for c in file_chunks]))

    bm25 = BM25Index()
    bm25.build(chunks, contexts)
    try:
        bm25.save(Path(index_path))
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return

    print(f"Ingestion complete! Indexed {len(chunks)} chunks from "
          f"{len(files)} files into {index_path}.")


def search(query: str, k: int = 5,
           index_path: str = "data/processed/index.pkl") -> None:
    query_str = str(query).strip()
    if not query_str:
        print("Error: query must not be empty.", file=sys.stderr)
        return
    if k <= 0:
        print(f"Error: k must be positive, got {k}", file=sys.stderr)
        return

    idx_file = Path(index_path)
    if not idx_file.exists():
        print("Error: index file not found. Run 'index' first.",
              file=sys.stderr)
        return

    try:
        bm25 = BM25Index.load(idx_file)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError,
            ValueError) as exc:
        print(f"Error loading index: {exc}. Run 'index' to rebuild it.",
              file=sys.stderr)
        return

    results = bm25.search(query_str, k=k)
    if not results:
        print("Error: No matching results found.", file=sys.stderr)
        return

    for result in results:
        print(f"{result.file_path} [{result.first_character_index}:"
              f"{result.last_character_index}]")


def search_dataset(dataset_path: str, k: int = 10,
                   save_directory: str = "data/output/search_results",
                   index_path: str = "data/processed/index.pkl") -> None:
    if k <= 0:
        print(f"Error: k must be positive, got {k}", file=sys.stderr)
        return

    ds_file = Path(dataset_path)
    if not ds_file.exists() or not ds_file.is_file():
        print(f"Error: dataset file '{dataset_path}' does not exist.",
              file=sys.stderr)
        return

    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = RagDataset.model_validate_json(f.read())
    except (OSError, ValidationError, ValueError) as exc:
        print(f"Error loading dataset '{dataset_path}': {exc}",
              file=sys.stderr)
        return

    idx_file = Path(index_path)
    if not idx_file.exists() or not idx_file.is_file():
        print("Error: index file not found. Run 'index' first.",
              file=sys.stderr)
        return

    try:
        bm25 = BM25Index.load(idx_file)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError,
            ValueError) as exc:
        print(f"Error loading index: {exc}", file=sys.stderr)
        return

    results_list: list[MinimalSearchResults] = []
    for q in tqdm(dataset.rag_questions, desc="Searching"):
        chunks = bm25.search(q.question, k=k)
        sources: list[MinimalSource] = []
        for c in chunks:
            sources.append(
                MinimalSource(file_path=c.file_path,
                              first_character_index=c.first_character_index,
                              last_character_index=c.last_character_index))
        results_list.append(
            MinimalSearchResults(question_id=q.question_id,
                                 question=q.question,
                                 retrieved_sources=sources))

    output = StudentSearchResults(search_results=results_list, k=k)
    save_dir = Path(save_directory)
    out_file = save_dir / ds_file.name

    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(output.model_dump_json(indent=2))
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return

    print(f"Saved student_search_results to {out_file}")


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    results_file = Path(student_search_results_path)
    if not results_file.exists() or not results_file.is_file():
        print(f"Error: search results file '{student_search_results_path} "
              f"does not exist.", file=sys.stderr)
        return

    dataset_file = Path(dataset_path)
    if not dataset_file.exists() or not dataset_file.is_file():
        print(f"Error: dataset file '{dataset_path}' does not exist.",
              file=sys.stderr)
        return

    try:
        with open(results_file, "r", encoding="utf-8") as f1:
            student_results = StudentSearchResults.model_validate_json(
                f1.read())
        with open(dataset_file, "r", encoding="utf-8") as f2:
            dataset = RagDataset.model_validate_json(f2.read())
    except (OSError, ValidationError, ValueError) as exc:
        print(f"Error loading evaluation files: {exc}", file=sys.stderr)
        return

    if student_results.k <= 0:
        print(f"Error: invalid k={student_results.k} in search results.",
              file=sys.stderr)
        return

    answered: list[AnsweredQuestion] = []
    for q in dataset.rag_questions:
        if isinstance(q, AnsweredQuestion) and q.sources:
            answered.append(q)

    if not answered:
        print("Error: dataset contains no answered questions to evaluate.",
              file=sys.stderr)
        return

    cutoffs: list[int] = []
    for c in (1, 3, 5, 10):
        if c <= student_results.k:
            cutoffs.append(c)

    if not cutoffs:
        cutoffs = [student_results.k]

    for c in cutoffs:
        score = compute_recall_at_k(student_results, dataset, c)
        print(f"Recall@{c}: {score:.3f} ({score * 100:.1f}%)")


def answer(query: str, k: int = 5,
           index_path: str = "data/processed/index.pkl",
           model_name: str = "Qwen/Qwen3-0.6B",
           max_context_tokens: int = 3000) -> None:
    query_str = str(query).strip()
    if not query_str:
        print("Error: query must not be empty.", file=sys.stderr)
        return
    if k <= 0:
        print(f"Error: k must be positive, got {k}", file=sys.stderr)
        return

    idx_file = Path(index_path)
    if not idx_file.exists():
        print("Error: index file not found. Run 'index' first.",
              file=sys.stderr)
        return

    try:
        bm25 = BM25Index.load(idx_file)
    except (OSError, pickle.UnpicklingError, EOFError, AttributeError,
            ValueError) as exc:
        print(f"Error loading index: {exc}. Run 'index' to rebuild it.",
              file=sys.stderr)
        return

    chunks = bm25.search(query_str, k=k)
    sources: list[MinimalSource] = []
    for c in chunks:
        sources.append(
            MinimalSource(file_path=c.file_path,
                          first_character_index=c.first_character_index,
                          last_character_index=c.last_character_index))

    try:
        generator = AnswerGenerator(model_name=model_name,
                                    max_context_tokens=max_context_tokens)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error loading model '{model_name}': {exc}", file=sys.stderr)
        return

    response = generator.generate_answer(query_str, sources)
    print(response)


def answer_dataset(
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        model_name: str = "Qwen/Qwen3-0.6B",
        max_context_tokens: int = 3000) -> None:
    results_file = Path(student_search_results_path)
    if not results_file.exists() or not results_file.is_file():
        print(f"Error: search results file '{student_search_results_path}' "
              f"does not exist.", file=sys.stderr)
        return

    try:
        with open(results_file, "r", encoding="utf-8") as f:
            student_results = StudentSearchResults.model_validate_json(
                f.read())
    except (OSError, ValidationError, ValueError) as exc:
        print(f"Error loading search results: {exc}", file=sys.stderr)
        return

    try:
        generator = AnswerGenerator(model_name=model_name,
                                    max_context_tokens=max_context_tokens)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error loading model '{model_name}': {exc}", file=sys.stderr)
        return

    answers_list: list[MinimalAnswer] = []
    for item in tqdm(student_results.search_results,
                     desc="Generating answers"):
        ans = generator.generate_answer(item.question, item.retrieved_sources)
        answers_list.append(
            MinimalAnswer(question_id=item.question_id,
                          question=item.question,
                          retrieved_sources=item.retrieved_sources,
                          answer=ans))

    output = StudentSearchResultsAndAnswer(search_results=answers_list,
                                           k=student_results.k)
    save_dir = Path(save_directory)
    out_file = save_dir / results_file.name

    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(output.model_dump_json(indent=2))
    except OSError as exc:
        print(f"Error saving answers to '{out_file}': {exc}", file=sys.stderr)
        return

    print(f"Saved student_search_results_and_answer to {out_file}")


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "evaluate": evaluate,
        "answer": answer,
        "answer_dataset": answer_dataset
    })
