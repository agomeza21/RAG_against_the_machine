import shutil
from pathlib import Path

import pytest

from src.__main__ import index, search, evaluate, search_dataset
from src.__main__ import answer, answer_dataset
import src.__main__ as cli_module
from src.chunking import chunk_file
from src.bm25 import BM25Index
from src.models import (AnsweredQuestion, MinimalSource, RagDataset,
                        StudentSearchResults, UnansweredQuestion,
                        MinimalSearchResults, StudentSearchResultsAndAnswer)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_cli.py"
CORPUS = REPO_ROOT / "data" / "raw" / "vllm-0.10.1"


# ---------------------------------------------------------------------------
# chunk_file dispatcher
# ---------------------------------------------------------------------------

def test_chunk_file_routes_by_extension() -> None:
    """chunk_file dispatches .py to Python chunker and .md to Markdown."""
    py_code = "def a():\n    return 1\n\ndef b():\n    return 2\n"
    md_text = "# Title\n\nParagraph text.\n"

    py_chunks = chunk_file(py_code, "src/example.py", max_size=30)
    md_chunks = chunk_file(md_text, "docs/readme.md", max_size=100)

    assert len(py_chunks) == 2
    assert py_chunks[0].text.startswith("def a()")
    assert len(md_chunks) == 1
    assert md_chunks[0].text == md_text


# ---------------------------------------------------------------------------
# CLI: index and search commands
# ---------------------------------------------------------------------------

def test_index_and_search_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """index builds the file and search prints file [start:end] lines."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "guide.md").write_text(
        "# OpenAI Server\n\nLaunch with vllm serve.\n", encoding="utf-8"
    )
    (raw_dir / "lora.py").write_text(
        "def enable_lora():\n    return True\n", encoding="utf-8"
    )
    (raw_dir / "ignored.json").write_text(
        '{"note": "OpenAI server ignored"}\n', encoding="utf-8"
    )

    index_file = tmp_path / "processed" / "index.pkl"
    index(max_chunk_size=500, raw_dir=str(raw_dir), index_path=str(index_file))

    out_index = capsys.readouterr().out
    assert index_file.exists()
    assert "Ingestion complete! Indexed 2 chunks from 2 files" in out_index

    search(query="OpenAI server", k=2, index_path=str(index_file))
    out_search = capsys.readouterr().out.strip().splitlines()
    assert len(out_search) == 1
    assert "guide.md [0:" in out_search[0]


def test_index_handles_unreadable_utf8_files_gracefully(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Corrupt .py/.md files are skipped without crashing."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "broken.py").write_bytes(b"\xff\xfe\x00\x80invalid utf8")
    (raw_dir / "valid.md").write_text(
        "# Valid\n\nContent.\n", encoding="utf-8"
    )

    index_file = tmp_path / "processed" / "index.pkl"
    index(max_chunk_size=500, raw_dir=str(raw_dir), index_path=str(index_file))

    out = capsys.readouterr().out
    assert "Indexed 1 chunks" in out


def test_index_invalid_inputs_print_error_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Invalid max_chunk_size or missing directory print to stderr cleanly."""
    index_file = tmp_path / "index.pkl"

    index(max_chunk_size=0, raw_dir=str(tmp_path), index_path=str(index_file))
    err1 = capsys.readouterr().err
    assert "max_chunk_size must be positive" in err1
    assert not index_file.exists()

    index(
        max_chunk_size=500,
        raw_dir=str(tmp_path / "does_not_exist"),
        index_path=str(index_file),
    )
    err2 = capsys.readouterr().err
    assert "does not exist" in err2

    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    index(
        max_chunk_size=500,
        raw_dir=str(empty_dir),
        index_path=str(index_file),
    )
    err3 = capsys.readouterr().err
    assert "no indexable files" in err3
    assert not index_file.exists()


def test_search_degenerate_inputs_do_not_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing index, empty or numeric query and k<=0 print to stderr."""
    missing_idx = tmp_path / "missing.pkl"
    search(query="openai", k=5, index_path=str(missing_idx))
    err = capsys.readouterr().err
    assert "not found" in err

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "doc.md").write_text("port 8000 config\n", encoding="utf-8")
    idx_file = tmp_path / "index.pkl"
    index(max_chunk_size=500, raw_dir=str(raw_dir), index_path=str(idx_file))
    capsys.readouterr()

    search(query="", k=5, index_path=str(idx_file))
    assert "query must not be empty" in capsys.readouterr().err

    search(query="   ", k=5, index_path=str(idx_file))
    assert "query must not be empty" in capsys.readouterr().err

    search(query="port", k=0, index_path=str(idx_file))
    assert "k must be positive" in capsys.readouterr().err

    search(query="port", k=-2, index_path=str(idx_file))
    assert "k must be positive" in capsys.readouterr().err

    search(query=8000, k=1, index_path=str(idx_file))  # type: ignore[arg-type]
    out_num = capsys.readouterr().out
    assert "doc.md [0:" in out_num

    search(query="nonexistentwordxyz", k=5, index_path=str(idx_file))
    assert "No matching results found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file and real vLLM corpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(), reason="tests/sample_cli.py")
def test_fixture_file_index_and_search(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Indexing and searching the custom fixture file returns a range."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    shutil.copy(FIXTURE, raw_dir / "sample_cli.py")

    idx_file = tmp_path / "processed" / "fixture.pkl"
    index(max_chunk_size=120, raw_dir=str(raw_dir), index_path=str(idx_file))
    capsys.readouterr()

    search(query="launch openai server", k=1, index_path=str(idx_file))
    out = capsys.readouterr().out.strip()
    assert "sample_cli.py [" in out


@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
def test_index_and_search_on_real_corpus_subset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end test on a real subfolder of the vLLM corpus."""
    real_subdir = CORPUS / "docs" / "getting_started"
    if not real_subdir.exists():
        pytest.skip("docs/getting_started not found in corpus")

    idx_file = tmp_path / "processed" / "real_sub.pkl"
    index(
        max_chunk_size=2000,
        raw_dir=str(real_subdir),
        index_path=str(idx_file),
    )
    capsys.readouterr()

    search(query="quickstart install vllm", k=3, index_path=str(idx_file))
    lines = capsys.readouterr().out.strip().splitlines()
    assert 1 <= len(lines) <= 3
    for line in lines:
        assert "docs/getting_started/" in line
        assert "[" in line and line.endswith("]")


def test_index_normalizes_absolute_raw_dir_to_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing an absolute raw_dir stores paths relative to CWD."""
    monkeypatch.chdir(tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "notes.txt").write_text("hello world\n", encoding="utf-8")

    idx_file = tmp_path / "index.pkl"
    index(
        max_chunk_size=500,
        raw_dir=str(raw_dir.resolve()),
        index_path=str(idx_file),
    )

    bm25 = BM25Index.load(idx_file)
    assert len(bm25.chunks) == 1
    assert bm25.chunks[0].file_path == "data/raw/notes.txt"


# ---------------------------------------------------------------------------
# CLI: search_dataset and evaluate commands
# ---------------------------------------------------------------------------

def test_search_dataset_and_evaluate_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """search_dataset writes StudentSearchResults and evaluate scores it."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    md_file = raw_dir / "guide.md"
    md_text = "# OpenAI Server\n\nStart with vllm serve.\n"
    md_file.write_text(md_text, encoding="utf-8")

    idx_file = tmp_path / "processed" / "index.pkl"
    index(max_chunk_size=500, raw_dir=str(raw_dir), index_path=str(idx_file))
    capsys.readouterr()

    # After index(), chunks store paths relative to CWD; read stored path
    bm25 = BM25Index.load(idx_file)
    stored_path = bm25.chunks[0].file_path

    dataset_file = tmp_path / "dataset_docs.json"
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="How to start the OpenAI server?",
                sources=[
                    MinimalSource(
                        file_path=stored_path,
                        first_character_index=0,
                        last_character_index=len(md_text),
                    )
                ],
                answer="Run vllm serve.",
            )
        ]
    )
    dataset_file.write_text(dataset.model_dump_json(indent=2),
                            encoding="utf-8")

    out_dir = tmp_path / "output" / "search_results"
    search_dataset(
        dataset_path=str(dataset_file),
        k=5,
        save_directory=str(out_dir),
        index_path=str(idx_file),
    )
    out_msg = capsys.readouterr().out
    saved_json = out_dir / "dataset_docs.json"
    assert saved_json.exists()
    assert "Saved student_search_results" in out_msg

    parsed = StudentSearchResults.model_validate_json(
        saved_json.read_text(encoding="utf-8")
    )
    assert parsed.k == 5
    assert len(parsed.search_results) == 1

    evaluate(
        student_search_results_path=str(saved_json),
        dataset_path=str(dataset_file),
    )
    eval_out = capsys.readouterr().out
    assert "Recall@1: 1.000 (100.0%)" in eval_out
    assert "Recall@5: 1.000 (100.0%)" in eval_out


def test_search_dataset_and_evaluate_degenerate_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing files, malformed JSON, k<=0, and unanswered datasets fail
    cleanly."""
    search_dataset(
        dataset_path=str(tmp_path / "missing.json"),
        k=5,
        save_directory=str(tmp_path / "out"),
    )
    assert "does not exist" in capsys.readouterr().err

    broken_json = tmp_path / "broken.json"
    broken_json.write_text("{not valid json", encoding="utf-8")
    search_dataset(
        dataset_path=str(broken_json),
        k=5,
        save_directory=str(tmp_path / "out"),
    )
    assert "Error loading dataset" in capsys.readouterr().err

    search_dataset(
        dataset_path=str(broken_json),
        k=0,
        save_directory=str(tmp_path / "out"),
    )
    assert "k must be positive" in capsys.readouterr().err

    evaluate(
        student_search_results_path=str(tmp_path / "no_results.json"),
        dataset_path=str(broken_json),
    )
    assert "does not exist" in capsys.readouterr().err

    # Unanswered dataset passed to evaluate should report an error cleanly
    unanswered_file = tmp_path / "unanswered.json"
    unanswered_ds = RagDataset(
        rag_questions=[UnansweredQuestion(question_id="q1", question="Hi?")]
    )
    unanswered_file.write_text(
        unanswered_ds.model_dump_json(), encoding="utf-8"
    )
    valid_results_file = tmp_path / "res.json"
    valid_results = StudentSearchResults(search_results=[], k=5)
    valid_results_file.write_text(
        valid_results.model_dump_json(), encoding="utf-8"
    )
    evaluate(
        student_search_results_path=str(valid_results_file),
        dataset_path=str(unanswered_file),
    )
    assert "no answered questions" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# CLI: answer and answer_dataset commands
# ---------------------------------------------------------------------------

class _StubGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B",
                 max_context_tokens: int = 3000) -> None:
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens

    def generate_answer(
        self, question: str, sources: list[MinimalSource]
    ) -> str:
        return f"Answer to '{question}' using {len(sources)} source(s)."


def test_answer_and_answer_dataset_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """answer prints response and answer_dataset writes validated JSON."""
    monkeypatch.setattr(cli_module, "AnswerGenerator", _StubGenerator)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "guide.md").write_text(
        "# OpenAI Server\n\nLaunch with vllm serve.\n", encoding="utf-8"
    )
    idx_file = tmp_path / "processed" / "index.pkl"
    index(max_chunk_size=500, raw_dir=str(raw_dir), index_path=str(idx_file))
    capsys.readouterr()

    answer(query="OpenAI server", k=2, index_path=str(idx_file))
    out_ans = capsys.readouterr().out.strip()
    assert "Answer to 'OpenAI server' using 1 source(s)." == out_ans

    bm25 = BM25Index.load(idx_file)
    stored_path = bm25.chunks[0].file_path
    sr_file = tmp_path / "search_results.json"
    sr_payload = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="How to launch?",
                retrieved_sources=[
                    MinimalSource(
                        file_path=stored_path,
                        first_character_index=0,
                        last_character_index=20,
                    )
                ],
            )
        ],
        k=2,
    )
    sr_file.write_text(sr_payload.model_dump_json(indent=2), encoding="utf-8")

    out_dir = tmp_path / "answers_out"
    answer_dataset(
        student_search_results_path=str(sr_file),
        save_directory=str(out_dir),
    )
    msg = capsys.readouterr().out
    saved = out_dir / "search_results.json"
    assert saved.exists()
    assert "Saved student_search_results_and_answer" in msg

    parsed = StudentSearchResultsAndAnswer.model_validate_json(
        saved.read_text(encoding="utf-8")
    )
    assert parsed.k == 2
    assert len(parsed.search_results) == 1
    assert "Answer to 'How to launch?'" in parsed.search_results[0].answer


def test_answer_and_answer_dataset_degenerate_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Empty query, k<=0, missing index, and bad JSON fail without
    traceback."""
    answer(query="", k=5, index_path=str(tmp_path / "missing.pkl"))
    assert "query must not be empty" in capsys.readouterr().err

    answer(query="openai", k=0, index_path=str(tmp_path / "missing.pkl"))
    assert "k must be positive" in capsys.readouterr().err

    answer(query="openai", k=5, index_path=str(tmp_path / "missing.pkl"))
    assert "not found" in capsys.readouterr().err

    answer_dataset(
        student_search_results_path=str(tmp_path / "no_such_file.json"),
        save_directory=str(tmp_path / "out"),
    )
    assert "does not exist" in capsys.readouterr().err

    broken = tmp_path / "broken.json"
    broken.write_text("{broken", encoding="utf-8")
    answer_dataset(
        student_search_results_path=str(broken),
        save_directory=str(tmp_path / "out"),
    )
    assert "Error loading search results" in capsys.readouterr().err
