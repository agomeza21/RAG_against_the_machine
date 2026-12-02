import json
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from src.__main__ import index
from src.bm25 import BM25Index
from src.chunking import (chunk_file, chunk_markdown, chunk_python,
                          chunk_text)
from src.models import Chunk

FILE_PATH = "data/raw/vllm-0.10.1/CMakeLists.txt"
REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_txt_chunking.txt"
CORPUS = REPO_ROOT / "data" / "raw" / "vllm-0.10.1"
DATASET = (REPO_ROOT / "data" / "datasets" / "AnsweredQuestions"
           / "dataset_docs_public.json")


def assert_valid_chunks(text: str, chunks: list[Chunk], max_size: int,
                        file_path: str = FILE_PATH) -> None:
    """Check the invariants every correct chunking must satisfy."""
    if text == "":
        assert chunks == []
        return

    assert chunks, "non-empty text must produce at least one chunk"
    assert chunks[0].first_character_index == 0
    assert chunks[-1].last_character_index == len(text)

    for previous, current in zip(chunks, chunks[1:]):
        # No gaps and no overlaps between consecutive chunks.
        assert previous.last_character_index == current.first_character_index

    for chunk in chunks:
        first = chunk.first_character_index
        last = chunk.last_character_index
        assert chunk.file_path == file_path
        assert 0 <= first < last <= len(text)
        assert last - first <= max_size
        assert len(chunk.text) <= max_size
        assert chunk.text == text[first:last]

    assert "".join(chunk.text for chunk in chunks) == text


def iou(first_a: int, last_a: int, first_b: int, last_b: int) -> float:
    """Intersection over union of two [first, last) character ranges."""
    intersection = max(0, min(last_a, last_b) - max(first_a, first_b))
    union = (last_a - first_a) + (last_b - first_b) - intersection
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Trivial and degenerate inputs
# ---------------------------------------------------------------------------

def test_empty_text_returns_no_chunks() -> None:
    """An empty file produces no chunks."""
    assert chunk_text("", FILE_PATH, 2000) == []


def test_short_text_is_a_single_chunk() -> None:
    """Text that fits in max_size is returned whole."""
    text = "# Build options\nset(A 1)\n"
    chunks = chunk_text(text, FILE_PATH, 2000)
    assert len(chunks) == 1
    assert chunks[0].first_character_index == 0
    assert chunks[0].last_character_index == len(text)
    assert_valid_chunks(text, chunks, 2000)


def test_text_of_exactly_max_size_is_a_single_chunk() -> None:
    """The size limit is inclusive: len == max_size still fits."""
    text = "a" * 50
    chunks = chunk_text(text, FILE_PATH, 50)
    assert len(chunks) == 1
    assert_valid_chunks(text, chunks, 50)


def test_text_one_char_over_max_size_is_split() -> None:
    """One extra character forces a split."""
    text = "a" * 51
    chunks = chunk_text(text, FILE_PATH, 50)
    assert len(chunks) == 2
    assert_valid_chunks(text, chunks, 50)


@pytest.mark.parametrize("text", ["\n", "\n\n\n", "   ", " \n \n"])
def test_whitespace_only_text(text: str) -> None:
    """Whitespace-only files do not crash and keep the invariants."""
    assert_valid_chunks(text, chunk_text(text, FILE_PATH, 2000), 2000)


def test_no_trailing_newline() -> None:
    """A last line without '\\n' is still covered."""
    text = "# A\nset(A 1)\n\n# B\nlast line without newline"
    chunks = chunk_text(text, FILE_PATH, 25)
    assert_valid_chunks(text, chunks, 25)
    assert chunks[-1].text.endswith("newline")


@pytest.mark.parametrize("max_size", [0, -1, -5])
def test_invalid_max_size_raises_value_error(max_size: int) -> None:
    """A non-positive max_size is a clear error, never silent data loss."""
    with pytest.raises(ValueError):
        chunk_text("some text\n", FILE_PATH, max_size)


# ---------------------------------------------------------------------------
# '#' lines are comments in plain text, not headings
# ---------------------------------------------------------------------------

def test_hash_lines_are_not_headings() -> None:
    """chunk_text never splits at '# ' lines; chunk_markdown does."""
    text = "# one\nA=1\n# two\nB=2\n# three\nC=3\n"
    as_text = chunk_text(text, FILE_PATH, 20)
    as_markdown = chunk_markdown(text, FILE_PATH, 20)
    assert_valid_chunks(text, as_text, 20)
    assert_valid_chunks(text, as_markdown, 20)
    assert len(as_text) == 2
    assert len(as_markdown) == 3


def test_comment_stays_with_the_code_below_it() -> None:
    """A '# comment' line is packed with its neighbours, not isolated."""
    text = "# note\nA=1\nB=2\n"
    chunks = chunk_text(text, FILE_PATH, 2000)
    assert len(chunks) == 1
    assert chunks[0].text == text


# ---------------------------------------------------------------------------
# Routing: chunk_file picks the chunker from the file extension
# ---------------------------------------------------------------------------

ROUTING_TEXT = "x = 1\n# note\ny = 2\n\nz = 3\n"
Chunker = Callable[[str, str, int], list[Chunk]]


@pytest.mark.parametrize("file_path, expected", [
    ("data/raw/vllm-0.10.1/a.py", chunk_python),
    ("data/raw/vllm-0.10.1/a.md", chunk_markdown),
    ("data/raw/vllm-0.10.1/a.txt", chunk_text),
    ("data/raw/vllm-0.10.1/CMakeLists.txt", chunk_text),
    ("data/raw/vllm-0.10.1/a.rst", chunk_text),
    ("data/raw/vllm-0.10.1/LICENSE", chunk_text),
])
def test_chunk_file_picks_the_right_chunker(file_path: str,
                                            expected: Chunker) -> None:
    """Each extension is handled by the chunker meant for it."""
    assert (chunk_file(ROUTING_TEXT, file_path, 10)
            == expected(ROUTING_TEXT, file_path, 10))


def test_txt_and_md_are_chunked_differently() -> None:
    """The same text gives different chunks as .txt and as .md."""
    text = "# one\nA=1\n# two\nB=2\n# three\nC=3\n"
    as_txt = chunk_file(text, "data/raw/vllm-0.10.1/a.txt", 20)
    as_md = chunk_file(text, "data/raw/vllm-0.10.1/a.md", 20)
    assert len(as_txt) == 2
    assert len(as_md) == 3


# ---------------------------------------------------------------------------
# Splitting by paragraphs and by lines
# ---------------------------------------------------------------------------

def test_groups_whole_paragraphs_without_cutting_them() -> None:
    """Paragraphs are packed together up to max_size, never cut."""
    text = "\n\n".join(letter * 40 for letter in "abcdef") + "\n"
    chunks = chunk_text(text, FILE_PATH, 100)
    assert_valid_chunks(text, chunks, 100)
    assert len(chunks) == 3
    for chunk in chunks:
        for letter in set(chunk.text) - {"\n"}:
            assert chunk.text.count(letter) == 40


def test_long_line_is_hard_cut_in_max_size_pieces() -> None:
    """A single line longer than max_size is cut as a last resort."""
    text = "x" * 5000
    chunks = chunk_text(text, FILE_PATH, 2000)
    assert_valid_chunks(text, chunks, 2000)
    assert [len(c.text) for c in chunks] == [2000, 2000, 1000]


def test_long_line_between_normal_lines() -> None:
    """The text before and after an oversized line is preserved."""
    text = "short\n" + "y" * 250 + "\nend\n"
    chunks = chunk_text(text, FILE_PATH, 100)
    assert_valid_chunks(text, chunks, 100)
    assert chunks[0].text.startswith("short")
    assert chunks[-1].text.endswith("end\n")


def test_max_size_of_one_character() -> None:
    """The extreme case: every chunk is a single character."""
    text = "# A\nhi\n"
    chunks = chunk_text(text, FILE_PATH, 1)
    assert_valid_chunks(text, chunks, 1)
    assert len(chunks) == len(text)


# ---------------------------------------------------------------------------
# Offsets with awkward characters
# ---------------------------------------------------------------------------

def test_crlf_line_endings() -> None:
    """'\\r\\n' counts as two characters and offsets stay exact."""
    text = "# A\r\nset(A 1)\r\n\r\n# B\r\nset(B 2)\r\n"
    chunks = chunk_text(text, FILE_PATH, 20)
    assert_valid_chunks(text, chunks, 20)
    assert any(chunk.text.startswith("# B") for chunk in chunks)


def test_offsets_are_characters_not_bytes() -> None:
    """Accents and emojis are one character each, as in text[a:b]."""
    text = "# Título ñandú\nCafé ☕ 😀 con acentos áéíóú\n\n# Fin\n😀\n"
    chunks = chunk_text(text, FILE_PATH, 25)
    assert_valid_chunks(text, chunks, 25)


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file, random documents
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(),
                    reason="tests/sample_txt_chunking.txt")
@pytest.mark.parametrize("max_size", [1, 2, 5, 10, 20, 50, 100, 500, 2000])
def test_fixture_file_for_many_max_sizes(max_size: int) -> None:
    """The hand-written fixture satisfies the invariants at any size."""
    text = FIXTURE.read_text(encoding="utf-8")
    chunks = chunk_text(text, FILE_PATH, max_size)
    assert_valid_chunks(text, chunks, max_size)


@pytest.mark.skipif(not FIXTURE.exists(),
                    reason="tests/sample_txt_chunking.txt")
def test_fixture_keeps_comment_block_with_its_code() -> None:
    """The '# Compiler flags' block is not split from the lines below."""
    text = FIXTURE.read_text(encoding="utf-8")
    chunks = chunk_text(text, FILE_PATH, 250)
    assert_valid_chunks(text, chunks, 250)
    assert len(chunks) > 1
    holders = [c for c in chunks if "# Compiler flags" in c.text]
    assert len(holders) == 1
    assert "set(CMAKE_CXX_STANDARD 17)" in holders[0].text


def random_text(rng: random.Random) -> str:
    """Build a messy CMake-like document from random pieces."""
    pieces = [
        "# ", "## ", "#\n", "```\n", "\n", "\n\n", " ", "set(X Y)",
        "x" * 30, "ñ😀", "\r\n", "#hashtag", "- item\n", "A=1\n",
    ]
    count = rng.randint(0, 60)
    return "".join(rng.choice(pieces) for _ in range(count))


def test_random_documents_keep_all_invariants() -> None:
    """300 seeded random documents, random sizes: invariants hold."""
    rng = random.Random(1234)
    for _ in range(300):
        text = random_text(rng)
        max_size = rng.randint(1, 120)
        chunks = chunk_text(text, FILE_PATH, max_size)
        assert_valid_chunks(text, chunks, max_size)


# ---------------------------------------------------------------------------
# Indexing: the index command really picks up .txt files
# ---------------------------------------------------------------------------

def test_index_includes_txt_files(tmp_path: Path) -> None:
    """index keeps .txt, .md and .py files and ignores everything else."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("alpha beta\n", encoding="utf-8")
    (raw / "b.md").write_text("# B\n\ngamma\n", encoding="utf-8")
    (raw / "c.py").write_text("x = 1\n", encoding="utf-8")
    (raw / "d.json").write_text('{"k": "delta"}\n', encoding="utf-8")
    index_path = tmp_path / "processed" / "index.pkl"

    index(max_chunk_size=2000, raw_dir=str(raw), index_path=str(index_path))

    loaded = BM25Index.load(index_path)
    names = {Path(chunk.file_path).name for chunk in loaded.chunks}
    assert names == {"a.txt", "b.md", "c.py"}


# ---------------------------------------------------------------------------
# The real corpus and the real dataset
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
@pytest.mark.parametrize("max_size", [500, 2000])
def test_every_txt_file_of_the_corpus(max_size: int) -> None:
    """Real vLLM .txt files: no file may break the invariants."""
    checked = 0
    for path in sorted(CORPUS.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        file_path = path.relative_to(REPO_ROOT).as_posix()
        chunks = chunk_file(text, file_path, max_size)
        assert_valid_chunks(text, chunks, max_size, file_path)
        checked += 1
    assert checked > 0


@pytest.mark.skipif(not (CORPUS / "CMakeLists.txt").exists(),
                    reason="CMakeLists.txt not available")
def test_cmakelists_is_split_into_enough_chunks() -> None:
    """A long CMakeLists.txt needs at least len / 2000 chunks."""
    path = CORPUS / "CMakeLists.txt"
    text = path.read_text(encoding="utf-8")
    file_path = path.relative_to(REPO_ROOT).as_posix()
    chunks = chunk_file(text, file_path, 2000)
    assert_valid_chunks(text, chunks, 2000, file_path)
    assert len(chunks) >= -(-len(text) // 2000)


@pytest.mark.skipif(not (CORPUS.exists() and DATASET.exists()),
                    reason="data/raw or the docs dataset not available")
def test_txt_sources_of_the_dataset_are_reachable() -> None:
    """Each .txt source of the docs dataset overlaps a chunk (IoU > 0.05)."""
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    checked = 0
    for question in data["rag_questions"]:
        for source in question["sources"]:
            file_path = source["file_path"]
            if not file_path.endswith(".txt"):
                continue
            text = (REPO_ROOT / file_path).read_text(encoding="utf-8")
            chunks = chunk_file(text, file_path, 2000)
            best = max(
                iou(chunk.first_character_index,
                    chunk.last_character_index,
                    source["first_character_index"],
                    source["last_character_index"])
                for chunk in chunks
            )
            assert best > 0.05, file_path
            checked += 1
    assert checked > 0
