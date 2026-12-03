import random
from pathlib import Path

import pytest

from src.chunking import _parse_lines, chunk_markdown
from src.models import Chunk

FILE_PATH = "data/raw/vllm-0.10.1/docs/example.md"
REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_md_chunking.md"
CORPUS = REPO_ROOT / "data" / "raw" / "vllm-0.10.1"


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


# ---------------------------------------------------------------------------
# Trivial and degenerate inputs
# ---------------------------------------------------------------------------

def test_empty_text_returns_no_chunks() -> None:
    """An empty file produces no chunks."""
    assert chunk_markdown("", FILE_PATH, 2000) == []


def test_short_text_is_a_single_chunk() -> None:
    """Text that fits in max_size is returned whole."""
    text = "# Title\n\nSome text.\n"
    chunks = chunk_markdown(text, FILE_PATH, 2000)
    assert len(chunks) == 1
    assert chunks[0].first_character_index == 0
    assert chunks[0].last_character_index == len(text)
    assert_valid_chunks(text, chunks, 2000)


def test_text_of_exactly_max_size_is_a_single_chunk() -> None:
    """The size limit is inclusive: len == max_size still fits."""
    text = "a" * 50
    chunks = chunk_markdown(text, FILE_PATH, 50)
    assert len(chunks) == 1
    assert_valid_chunks(text, chunks, 50)


def test_text_one_char_over_max_size_is_split() -> None:
    """One extra character forces a split."""
    text = "a" * 51
    chunks = chunk_markdown(text, FILE_PATH, 50)
    assert len(chunks) == 2
    assert_valid_chunks(text, chunks, 50)


@pytest.mark.parametrize("text", ["\n", "\n\n\n", "   ", " \n \n"])
def test_whitespace_only_text(text: str) -> None:
    """Whitespace-only files do not crash and keep the invariants."""
    assert_valid_chunks(text, chunk_markdown(text, FILE_PATH, 2000), 2000)


def test_no_trailing_newline() -> None:
    """A last line without '\\n' is still covered."""
    text = "# A\n\nfirst\n\n# B\n\nlast line without newline"
    chunks = chunk_markdown(text, FILE_PATH, 30)
    assert_valid_chunks(text, chunks, 30)
    assert chunks[-1].text.endswith("newline")


@pytest.mark.parametrize("max_size", [0, -1, -5])
def test_invalid_max_size_raises_value_error(max_size: int) -> None:
    """A non-positive max_size is a clear error, never silent data loss."""
    with pytest.raises(ValueError):
        chunk_markdown("some text\n", FILE_PATH, max_size)


# ---------------------------------------------------------------------------
# Splitting by headings
# ---------------------------------------------------------------------------

def test_splits_at_top_level_headings() -> None:
    """Each '# ' section becomes its own chunk when the file is too big."""
    text = "# One\n\n" + "a" * 20 + "\n\n# Two\n\n" + "b" * 20 + "\n"
    chunks = chunk_markdown(text, FILE_PATH, 40)
    assert_valid_chunks(text, chunks, 40)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# One")
    assert chunks[1].text.startswith("# Two")


def test_falls_back_to_lower_level_headings() -> None:
    """One huge '# ' section is split at its '## ' subsections."""
    text = (
        "# Doc\n\nintro\n\n"
        "## One\n\n" + "a" * 30 + "\n\n"
        "## Two\n\n" + "b" * 30 + "\n"
    )
    chunks = chunk_markdown(text, FILE_PATH, 60)
    assert_valid_chunks(text, chunks, 60)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# Doc")
    assert "## One" in chunks[0].text
    assert chunks[1].text.startswith("## Two")


def test_merges_small_consecutive_sibling_sections() -> None:
    """Tiny sibling sections are packed together up to max_size."""
    text = (
        "# S1\nhi\n"
        "# S2\nhi\n"
        "# S3\nhi\n"
        "# S4\nhi\n"
        "# S5\nhi\n"
        "# S6\nhi\n"
    )
    chunks = chunk_markdown(text, FILE_PATH, 30)
    assert_valid_chunks(text, chunks, 30)
    assert len(chunks) == 2
    assert len(chunks[0].text) == 24
    assert len(chunks[1].text) == 24


def test_preamble_before_first_heading_is_kept() -> None:
    """Text before the first heading is not lost."""
    text = "preamble line\n\n# Title\n\n" + "a" * 30 + "\n"
    chunks = chunk_markdown(text, FILE_PATH, 40)
    assert_valid_chunks(text, chunks, 40)
    assert chunks[0].text.startswith("preamble line")


def test_hash_inside_code_block_is_not_a_heading() -> None:
    """A '# comment' inside a fenced block must not start a new chunk."""
    text = (
        "# Title\n\n"
        "```python\n# not a heading\nx = 1\n```\n\n"
        "# Second\n\ntext\n"
    )
    chunks = chunk_markdown(text, FILE_PATH, 50)
    assert_valid_chunks(text, chunks, 50)
    assert len(chunks) == 2
    assert "# not a heading" in chunks[0].text
    assert chunks[1].text.startswith("# Second")


def test_tilde_and_four_backtick_fences_ignore_inner_hashes() -> None:
    """Fences opened with ~~~ or ```` only close with a matching fence."""
    text = (
        "# Title\n\n"
        "````markdown\n"
        "```python\n"
        "# comment inside nested fence\n"
        "```\n"
        "# still inside four-backtick block\n"
        "````\n\n"
        "~~~\n"
        "# comment inside tilde block\n"
        "~~~\n\n"
        "# Second\n\ntext\n"
    )
    chunks = chunk_markdown(text, FILE_PATH, 150)
    assert_valid_chunks(text, chunks, 150)
    assert len(chunks) == 2
    assert "# comment inside nested fence" in chunks[0].text
    assert "# still inside four-backtick block" in chunks[0].text
    assert "# comment inside tilde block" in chunks[0].text
    assert chunks[1].text.startswith("# Second")


def test_unclosed_code_fence_does_not_crash() -> None:
    """An opening fence without a closing one swallows the rest safely."""
    text = "# A\n\n```\n# looks like a heading\n\nmore\n" * 3
    assert_valid_chunks(text, chunk_markdown(text, FILE_PATH, 30), 30)


# ---------------------------------------------------------------------------
# Splitting by paragraphs and by lines
# ---------------------------------------------------------------------------

def test_groups_whole_paragraphs_without_cutting_them() -> None:
    """Without headings, paragraphs are packed together, never cut."""
    text = "\n\n".join(letter * 40 for letter in "abcdef") + "\n"
    chunks = chunk_markdown(text, FILE_PATH, 100)
    assert_valid_chunks(text, chunks, 100)
    assert len(chunks) == 3
    for chunk in chunks:
        for letter in set(chunk.text) - {"\n"}:
            assert chunk.text.count(letter) == 40


def test_long_line_is_hard_cut_in_max_size_pieces() -> None:
    """A single line longer than max_size is cut as a last resort."""
    text = "x" * 5000
    chunks = chunk_markdown(text, FILE_PATH, 2000)
    assert_valid_chunks(text, chunks, 2000)
    assert [len(c.text) for c in chunks] == [2000, 2000, 1000]


def test_long_line_between_normal_lines() -> None:
    """The text before and after an oversized line is preserved."""
    text = "short\n" + "y" * 250 + "\nend\n"
    chunks = chunk_markdown(text, FILE_PATH, 100)
    assert_valid_chunks(text, chunks, 100)
    assert chunks[0].text.startswith("short")
    assert chunks[-1].text.endswith("end\n")


def test_max_size_of_one_character() -> None:
    """The extreme case: every chunk is a single character."""
    text = "# A\n\nhi\n"
    chunks = chunk_markdown(text, FILE_PATH, 1)
    assert_valid_chunks(text, chunks, 1)
    assert len(chunks) == len(text)


# ---------------------------------------------------------------------------
# Offsets with awkward characters
# ---------------------------------------------------------------------------

def test_crlf_line_endings() -> None:
    """'\\r\\n' counts as two characters and offsets stay exact."""
    text = "# A\r\n\r\nbody\r\n\r\n# B\r\n\r\nbody\r\n"
    chunks = chunk_markdown(text, FILE_PATH, 20)
    assert_valid_chunks(text, chunks, 20)
    assert any(chunk.text.startswith("# B") for chunk in chunks)


def test_offsets_are_characters_not_bytes() -> None:
    """Accents and emojis are one character each, as in text[a:b]."""
    text = "# Título ñandú\n\nCafé ☕ 😀 con acentos áéíóú\n\n# Fin\n\n😀\n"
    chunks = chunk_markdown(text, FILE_PATH, 25)
    assert_valid_chunks(text, chunks, 25)


# ---------------------------------------------------------------------------
# _parse_lines (heading and offset detection)
# ---------------------------------------------------------------------------

def test_parse_lines_detects_heading_levels() -> None:
    """Only '#' to '######' followed by a space are headings."""
    text = (
        "# A\n## B\n###### F\n"
        "####### seven\n#hashtag\ntext\n"
    )
    levels = [line[3] for line in _parse_lines(text)]
    assert levels == [1, 2, 6, None, None, None]


def test_parse_lines_ignores_headings_inside_code_blocks() -> None:
    """Lines inside a fenced block never count as headings."""
    text = "```\n# comment\n## another\n```\n# Real\n"
    levels = [line[3] for line in _parse_lines(text)]
    assert levels == [None, None, None, None, 1]


def test_parse_lines_offsets_are_contiguous() -> None:
    """Line offsets tile the text and match the line contents."""
    text = "uno\r\ndos\n\ntrés\n# cuatro"
    parsed = _parse_lines(text)
    assert parsed[0][0] == 0
    assert parsed[-1][1] == len(text)
    for start, end, line, _ in parsed:
        assert text[start:end] == line
    for previous, current in zip(parsed, parsed[1:]):
        assert previous[1] == current[0]


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file, random documents, the real corpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(), reason="tests/sample_md_chunking.md")
@pytest.mark.parametrize("max_size", [1, 2, 5, 10, 20, 50, 100, 500, 2000])
def test_fixture_file_for_many_max_sizes(max_size: int) -> None:
    """The hand-written fixture satisfies the invariants at any size."""
    text = FIXTURE.read_text(encoding="utf-8")
    chunks = chunk_markdown(text, FILE_PATH, max_size)
    assert_valid_chunks(text, chunks, max_size)


def random_markdown(rng: random.Random) -> str:
    """Build a messy Markdown-like document from random pieces."""
    pieces = [
        "# ", "## ", "### ", "```\n", "\n", "\n\n", " ", "word ",
        "x" * 30, "ñ😀", "\r\n", "#hashtag", "- item\n", "| a | b |\n",
    ]
    count = rng.randint(0, 60)
    return "".join(rng.choice(pieces) for _ in range(count))


def test_random_documents_keep_all_invariants() -> None:
    """300 seeded random documents, random sizes: invariants hold."""
    rng = random.Random(1234)
    for _ in range(300):
        text = random_markdown(rng)
        max_size = rng.randint(1, 120)
        chunks = chunk_markdown(text, FILE_PATH, max_size)
        assert_valid_chunks(text, chunks, max_size)


@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
@pytest.mark.parametrize("max_size", [500, 2000])
def test_every_markdown_file_of_the_corpus(max_size: int) -> None:
    """Real vLLM .md files: no file may break the invariants."""
    checked = 0
    for path in sorted(CORPUS.rglob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        file_path = path.relative_to(REPO_ROOT).as_posix()
        chunks = chunk_markdown(text, file_path, max_size)
        assert_valid_chunks(text, chunks, max_size, file_path)
        checked += 1
    assert checked > 0
