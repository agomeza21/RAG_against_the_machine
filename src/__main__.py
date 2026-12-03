import os
import sys
import fire
import pickle
from tqdm import tqdm
from pathlib import Path
from src.bm25 import BM25Index
from src.chunking import chunk_file
from pydantic import ValidationError
from src.models import (Chunk, RagDataset, MinimalSearchResults,
                        MinimalSource, StudentSearchResults)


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
    for path in tqdm(files, desc="Chunking"):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        file_path_str = Path(os.path.relpath(path)).as_posix()
        chunks.extend(chunk_file(text, file_path_str, max_chunk_size))

    bm25 = BM25Index()
    bm25.build(chunks)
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


if __name__ == "__main__":
    fire.Fire({
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
    })
