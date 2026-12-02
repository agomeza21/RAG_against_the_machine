import ast
import random
from pathlib import Path

import pytest

from src.chunking import _group_into_python_blocks, _parse_lines, chunk_python
from src.models import Chunk

FILE_PATH = "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py"
REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_python_chunking.py"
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


def get_blocks_text(code: str) -> list[str]:
    """Helper to parse code and return the text of each grouped block."""
    parsed_lines = _parse_lines(code)
    tree = ast.parse(code)
    blocks = _group_into_python_blocks(parsed_lines, tree)
    return ["".join(line[2] for line in block) for block in blocks]


# ---------------------------------------------------------------------------
# _group_into_python_blocks (AST grouping, decorators, comments)
# ---------------------------------------------------------------------------

def test_empty_text_returns_no_blocks() -> None:
    """An empty file produces an empty list of blocks."""
    assert _group_into_python_blocks(_parse_lines(""), ast.parse("")) == []


def test_only_comments_and_whitespace_returns_single_block() -> None:
    """A file with no AST nodes returns all lines in a single block."""
    code = "# Header comment\n# Another comment\n\n   \n"
    parsed_lines = _parse_lines(code)
    blocks = _group_into_python_blocks(parsed_lines, ast.parse(code))
    assert len(blocks) == 1
    assert blocks[0] == parsed_lines


@pytest.mark.parametrize("code", [
    "x = 1\ny = 2\n",
    "# Intro\nimport sys\n\ndef foo():\n    return 1\n",
    "class MyClass:\n    def method(self):\n        pass\n",
    "def no_trailing_newline():\n    pass",
])
def test_blocks_reconstruct_exact_parsed_lines(code: str) -> None:
    """Flattening all blocks must equal parsed_lines without gaps or
    overlaps."""
    parsed_lines = _parse_lines(code)
    blocks = _group_into_python_blocks(parsed_lines, ast.parse(code))
    reconstructed = [line for block in blocks for line in block]
    assert reconstructed == parsed_lines


def test_decorator_and_attached_comment_stay_with_function() -> None:
    """Decorators and immediately preceding comments belong to their
    function."""
    code = (
        "import os\n"
        "\n"
        "# Starts the server\n"
        "@decorator\n"
        "def start():\n"
        "    pass\n"
        "\n"
        "def stop():\n"
        "    pass\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 3
    assert blocks[0] == "import os\n\n"
    assert blocks[1] == (
        "# Starts the server\n"
        "@decorator\n"
        "def start():\n"
        "    pass\n"
        "\n"
    )
    assert blocks[2] == "def stop():\n    pass\n"


def test_multiple_decorators_and_multiline_comments() -> None:
    """Multiple stacked decorators and multi-line comment headers stay
    together."""
    code = (
        "# Line 1 comment\n"
        "# Line 2 comment\n"
        "@dec_one\n"
        "@dec_two(arg=True)\n"
        "class Service:\n"
        "    def run(self):\n"
        "        pass\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 1
    assert blocks[0] == code


def test_comment_separated_by_blank_line_stays_with_previous_block() -> None:
    """A blank line stops upward comment scanning, keeping the comment
    above."""
    code = (
        "def first():\n"
        "    pass\n"
        "\n"
        "# Detached comment\n"
        "\n"
        "def second():\n"
        "    pass\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 2
    assert "# Detached comment" in blocks[0]
    assert blocks[1] == "def second():\n    pass\n"


def test_entire_class_stays_in_single_block() -> None:
    """Methods inside a class are not split into separate top-level blocks."""
    code = (
        "class Calculator:\n"
        "    def add(self, a, b):\n"
        "        return a + b\n"
        "\n"
        "    def sub(self, a, b):\n"
        "        return a - b\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 1
    assert blocks[0] == code


def test_multiple_statements_on_same_line() -> None:
    """Two statements on one line do not create empty blocks or IndexError."""
    code = (
        "import os; import sys\n"
        "x = 1; y = 2\n"
        "\n"
        "def foo():\n"
        "    return x + y\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 3
    assert blocks[0] == "import os; import sys\n"
    assert blocks[1] == "x = 1; y = 2\n\n"
    assert blocks[2] == "def foo():\n    return x + y\n"

    chunks = chunk_python(code, FILE_PATH, max_size=30)
    assert_valid_chunks(code, chunks, max_size=30)


# ---------------------------------------------------------------------------
# Trivial and degenerate inputs for chunk_python
# ---------------------------------------------------------------------------

def test_empty_text_returns_no_chunks() -> None:
    """An empty Python file produces no chunks."""
    assert chunk_python("", FILE_PATH, 2000) == []


def test_short_code_is_a_single_chunk() -> None:
    """Code that fits in max_size is returned whole."""
    code = "def greet():\n    return 'hi'\n"
    chunks = chunk_python(code, FILE_PATH, 2000)
    assert len(chunks) == 1
    assert chunks[0].first_character_index == 0
    assert chunks[0].last_character_index == len(code)
    assert_valid_chunks(code, chunks, 2000)


def test_code_of_exactly_max_size_is_a_single_chunk() -> None:
    """The size limit is inclusive: len == max_size still fits."""
    code = "x = " + "1" * 46
    chunks = chunk_python(code, FILE_PATH, 50)
    assert len(chunks) == 1
    assert_valid_chunks(code, chunks, 50)


def test_code_one_char_over_max_size_is_split() -> None:
    """One extra character forces a split."""
    code = "x = " + "1" * 47
    chunks = chunk_python(code, FILE_PATH, 50)
    assert len(chunks) == 2
    assert_valid_chunks(code, chunks, 50)


@pytest.mark.parametrize("code", ["\n", "\n\n\n", "   ", " \n \n",
                                  "# comment\n"])
def test_whitespace_and_comment_only_code(code: str) -> None:
    """Files without AST statements do not crash and keep the invariants."""
    assert_valid_chunks(code, chunk_python(code, FILE_PATH, 2000), 2000)


def test_no_trailing_newline() -> None:
    """A last line without '\\n' is still covered."""
    code = "def a():\n    pass\n\ndef b():\n    return 42"
    chunks = chunk_python(code, FILE_PATH, 25)
    assert_valid_chunks(code, chunks, 25)
    assert chunks[-1].text.endswith("42")


@pytest.mark.parametrize("max_size", [0, -1, -5])
def test_invalid_max_size_raises_value_error(max_size: int) -> None:
    """A non-positive max_size raises ValueError."""
    with pytest.raises(ValueError):
        chunk_python("x = 1\n", FILE_PATH, max_size)


# ---------------------------------------------------------------------------
# Packing, splitting oversized functions, and syntax fallback
# ---------------------------------------------------------------------------

def test_packs_small_functions_together_up_to_max_size() -> None:
    """Small top-level blocks are packed together while they fit."""
    code = (
        "def f1():\n    return 1\n\n"
        "def f2():\n    return 2\n\n"
        "def f3():\n    return 3\n"
    )
    chunks = chunk_python(code, FILE_PATH, 55)
    assert_valid_chunks(code, chunks, 55)
    assert len(chunks) == 2
    assert "def f1()" in chunks[0].text and "def f2()" in chunks[0].text
    assert chunks[1].text.startswith("def f3()")


def test_oversized_function_falls_back_to_line_splitting() -> None:
    """A function larger than max_size is split by lines without losing
    text."""
    code = (
        "def big():\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    d = 4\n"
        "    return a + b + c + d\n"
    )
    chunks = chunk_python(code, FILE_PATH, 30)
    assert_valid_chunks(code, chunks, 30)
    assert len(chunks) > 1


def test_docstring_only_file_is_single_chunk() -> None:
    """A Python file containing only a module docstring stays intact."""
    code = '"""Module docstring explaining the package."""\n'
    chunks = chunk_python(code, FILE_PATH, 2000)
    assert len(chunks) == 1
    assert chunks[0].text == code
    assert_valid_chunks(code, chunks, 2000)


def test_oversized_class_splits_at_method_boundaries() -> None:
    """A class larger than max_size splits between its methods."""
    code = (
        "# Engine wrapper\n"
        "class Engine:\n"
        "    def start(self):\n"
        "        x = 1\n"
        "        return x\n"
        "\n"
        "    # Stops the engine\n"
        "    def stop(self):\n"
        "        y = 2\n"
        "        return y\n"
    )
    chunks = chunk_python(code, FILE_PATH, 95)
    assert_valid_chunks(code, chunks, 95)
    assert len(chunks) == 2
    assert "# Engine wrapper\nclass Engine:" in chunks[0].text
    assert "def start(self):" in chunks[0].text
    assert "def stop(self):" not in chunks[0].text
    assert chunks[1].text.lstrip().startswith("# Stops the engine\n")
    assert "def stop(self):" in chunks[1].text


def test_long_single_line_is_hard_cut() -> None:
    """A single line longer than max_size is cut in max_size pieces."""
    code = "s = '" + "x" * 250 + "'\n"
    chunks = chunk_python(code, FILE_PATH, 100)
    assert_valid_chunks(code, chunks, 100)
    assert len(chunks) == 3


def test_syntax_error_falls_back_gracefully() -> None:
    """Invalid Python syntax does not crash chunk_python."""
    bad_code = "def broken(:\n    x = [1, 2\n\n# more text\ny = 3\n"
    chunks = chunk_python(bad_code, FILE_PATH, 25)
    assert_valid_chunks(bad_code, chunks, 25)


def test_max_size_of_one_character() -> None:
    """Extreme case: every chunk is a single character."""
    code = "def f():\n    pass\n"
    chunks = chunk_python(code, FILE_PATH, 1)
    assert_valid_chunks(code, chunks, 1)
    assert len(chunks) == len(code)


# ---------------------------------------------------------------------------
# Offsets with awkward characters
# ---------------------------------------------------------------------------

def test_crlf_line_endings() -> None:
    """'\\r\\n' counts as two characters and offsets stay exact."""
    code = "import os\r\n\r\ndef main():\r\n    return True\r\n"
    chunks = chunk_python(code, FILE_PATH, 22)
    assert_valid_chunks(code, chunks, 22)


def test_offsets_are_characters_not_bytes() -> None:
    """Accents and emojis in strings/comments preserve character indices."""
    code = "# Español ñandú 😀\ndef saludar():\n    return 'Café ☕'\n"
    chunks = chunk_python(code, FILE_PATH, 30)
    assert_valid_chunks(code, chunks, 30)


def test_form_feed_character_does_not_misalign_ast_lines() -> None:
    """Form feed (\\x0c) is not treated as a line break, matching ast."""
    code = (
        "s = 'before\x0cafter'\n"
        "\n"
        "def target():\n"
        "    return s\n"
    )
    blocks = get_blocks_text(code)
    assert len(blocks) == 2
    assert blocks[0] == "s = 'before\x0cafter'\n\n"
    assert blocks[1] == "def target():\n    return s\n"

    chunks = chunk_python(code, FILE_PATH, max_size=30)
    assert_valid_chunks(code, chunks, max_size=30)


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file, random Python code, and the real corpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture file not found")
@pytest.mark.parametrize("max_size", [1, 2, 5, 10, 20, 50, 100, 500, 2000])
def test_fixture_file_for_many_max_sizes(max_size: int) -> None:
    """The hand-written fixture satisfies the invariants at any size."""
    code = FIXTURE.read_text(encoding="utf-8")
    chunks = chunk_python(code, FILE_PATH, max_size)
    assert_valid_chunks(code, chunks, max_size)


def random_python(rng: random.Random) -> str:
    """Build synthetic Python modules from random valid/invalid snippets."""
    snippets = [
        "import os\n",
        "from typing import Any\n",
        "# A comment\n",
        "@decorator\ndef fn(x: int) -> int:\n    return x + 1\n",
        "class Box:\n    val = 10\n",
        "x = 'ñandú 😀'\n",
        "\n",
        "\r\n",
        "    # indented comment\n",
        "DATA = '" + "a" * 35 + "'\n",
    ]
    count = rng.randint(0, 40)
    return "".join(rng.choice(snippets) for _ in range(count))


def test_random_python_documents_keep_all_invariants() -> None:
    """300 seeded random Python files, random sizes: invariants hold."""
    rng = random.Random(1234)
    for _ in range(300):
        code = random_python(rng)
        max_size = rng.randint(1, 120)
        chunks = chunk_python(code, FILE_PATH, max_size)
        assert_valid_chunks(code, chunks, max_size)


@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
@pytest.mark.parametrize("max_size", [500, 2000])
def test_every_python_file_of_the_corpus(max_size: int) -> None:
    """Real vLLM .py files: no file may break the invariants."""
    checked = 0
    for path in sorted(CORPUS.rglob("*.py")):
        try:
            code = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        file_path = path.relative_to(REPO_ROOT).as_posix()
        chunks = chunk_python(code, file_path, max_size)
        assert_valid_chunks(code, chunks, max_size, file_path)
        checked += 1
    assert checked > 0
