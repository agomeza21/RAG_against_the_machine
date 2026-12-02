import random
import re
from pathlib import Path

import pytest

from src.tokenizer import tokenize

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_tokenizer.txt"
CORPUS = REPO_ROOT / "data" / "raw" / "vllm-0.10.1"


def assert_valid_tokens(tokens: list[str]) -> None:
    """Check invariants every token list must satisfy."""
    assert isinstance(tokens, list)
    for token in tokens:
        assert isinstance(token, str)
        assert token != ""
        assert token == token.lower()
        assert re.fullmatch(r"[a-z0-9_]+", token) is not None


# ---------------------------------------------------------------------------
# Unit tests: edge cases, camelCase, snake_case, mixed text
# ---------------------------------------------------------------------------

def test_empty_and_whitespace_return_empty_list() -> None:
    """Empty or punctuation-only strings produce no tokens."""
    assert tokenize("") == []
    assert tokenize("   \n\t  ") == []
    assert tokenize(".,;:!?()[]{}<>") == []


def test_lowercasing_and_punctuation_removal() -> None:
    """Words are lowercased and separated by non-alphanumeric characters."""
    text = "How to configure the OpenAI server?"
    assert tokenize(text) == [
        "how", "to", "configure", "the", "open", "ai", "server", "openai"
    ]


def test_splits_camel_case_and_acronyms() -> None:
    """camelCase and PascalCase emit subwords and the full lowercase token."""
    assert tokenize("maxModelLen") == ["max", "model", "len", "maxmodellen"]
    assert tokenize("OpenAIServingChat") == [
        "open", "ai", "serving", "chat", "openaiservingchat"
    ]
    assert tokenize("HTTPServer2") == ["http", "server2", "httpserver2"]


def test_splits_snake_case_and_keeps_full_identifier() -> None:
    """snake_case identifiers emit both subwords and the full token."""
    tokens = tokenize("enable_prefix_caching")
    assert tokens == [
        "enable", "prefix", "caching", "enable_prefix_caching"
    ]


def test_mixed_code_and_natural_language() -> None:
    """Mixed sentences keep words, split identifiers, and full tokens."""
    text = "Set max_model_len in AsyncLLMEngine."
    tokens = tokenize(text)
    assert tokens == [
        "set", "max", "model", "len", "in", "async", "llm", "engine",
        "max_model_len", "asyncllmengine",
    ]


@pytest.mark.parametrize("text", [
    "simple text",
    "def foo_bar(x: int) -> None:\n    return x + 1",
    "123 456",
])
def test_tokenizer_is_deterministic(text: str) -> None:
    """Calling tokenize twice on the same input yields identical tokens."""
    assert tokenize(text) == tokenize(text)


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file, random strings, and the real corpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(), reason="tests/sample_tokenizer.txt")
def test_fixture_file() -> None:
    """The hand-written fixture tokenizes cleanly and keeps expected tokens."""
    text = FIXTURE.read_text(encoding="utf-8")
    tokens = tokenize(text)
    assert_valid_tokens(tokens)
    for expected in [
        "open", "ai", "serving", "chat", "openaiservingchat",
        "enable_prefix_caching", "enable", "prefix", "caching",
        "async", "llm", "engine", "asyncllmengine",
        "max_model_len", "4096", "http", "server2", "httpserver2", "__init__",
    ]:
        assert expected in tokens


def test_random_documents_keep_all_invariants() -> None:
    """300 seeded random strings always produce clean, lowercase tokens."""
    rng = random.Random(1234)
    pieces = [
        "camelCase", "snake_case_var", "UPPERAcronym", "123", " ", "\n",
        "\r\n", "___", "!@#$%^&*()", "ñandú😀", "AsyncLLMEngine", "word",
    ]
    for _ in range(300):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 50)))
        tokens = tokenize(text)
        assert_valid_tokens(tokens)
        assert tokens == tokenize(text)


@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
def test_every_file_of_the_corpus() -> None:
    """Real vLLM .md and .py files tokenize without errors or invalid
    tokens."""
    checked = 0
    for pattern in ("*.md", "*.py"):
        for path in sorted(CORPUS.rglob(pattern)):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            tokens = tokenize(text)
            assert_valid_tokens(tokens)
            checked += 1
    assert checked > 0
