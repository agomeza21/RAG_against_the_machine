import math
import random
from pathlib import Path

import pytest

from src.bm25 import BM25Index
from src.chunking import chunk_markdown, chunk_python
from src.models import Chunk
from src.tokenizer import tokenize

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "sample_bm25.md"
CORPUS = REPO_ROOT / "data" / "raw" / "vllm-0.10.1"


def make_chunk(text: str, file_path: str = "doc.md") -> Chunk:
    """Helper to build a valid Chunk from a string."""
    return Chunk(
        file_path=file_path,
        first_character_index=0,
        last_character_index=len(text),
        text=text,
    )


def manual_bm25_score(index: BM25Index, query: str, chunk_id: int) -> float:
    """Reference BM25 score calculation for a single chunk."""
    score = 0.0
    chunk_tokens = tokenize(index.chunks[chunk_id].text)
    chunk_len = len(chunk_tokens)
    for token in tokenize(query):
        postings = index.inverted_index.get(token)
        if not postings or chunk_id not in postings:
            continue
        tf = postings[chunk_id]
        df = len(postings)
        idf = math.log(1 + (index.N - df + 0.5) / (df + 0.5))
        num = tf * (index.k1 + 1)
        den = tf + index.k1 * (
            1 - index.b + index.b * (chunk_len / index.avgdl)
        )
        score += idf * (num / den)
    return score


# ---------------------------------------------------------------------------
# Edge cases and degenerate inputs
# ---------------------------------------------------------------------------

def test_empty_index_returns_no_results() -> None:
    """Searching an empty index returns an empty list without crashing."""
    index = BM25Index()
    index.build([])
    assert index.N == 0
    assert index.avgdl == 0.0
    assert index.search("openai server", k=5) == []


@pytest.mark.parametrize("query", ["", "   ", "?!@#", "nonexistentwordxyz"])
def test_empty_or_unmatched_query_returns_no_results(query: str) -> None:
    """Empty queries or words absent from the corpus return []."""
    index = BM25Index()
    index.build([make_chunk("start the openai server")])
    assert index.search(query, k=5) == []


@pytest.mark.parametrize("k", [0, -1, -10])
def test_non_positive_k_returns_no_results(k: int) -> None:
    """A k <= 0 returns an empty list."""
    index = BM25Index()
    index.build([make_chunk("start the openai server")])
    assert index.search("openai", k=k) == []


def test_k_larger_than_matching_chunks_returns_all_matches() -> None:
    """Requesting more results than matches returns all matching chunks."""
    index = BM25Index()
    c1 = make_chunk("lora adapter config", "a.md")
    c2 = make_chunk("prefix caching setup", "b.md")
    index.build([c1, c2])
    results = index.search("lora", k=10)
    assert results == [c1]


# ---------------------------------------------------------------------------
# Study guide example (page 12-13) and BM25 properties
# ---------------------------------------------------------------------------

def test_study_guide_mini_corpus_ranking_and_scores() -> None:
    """Reproduces the exact A > C > B ranking and scores from page 12."""
    chunk_a = make_chunk("start the openai server with vllm serve", "a.md")
    chunk_b = make_chunk("configure lora adapters for the server", "b.md")
    chunk_c = make_chunk("openai client example with tools", "c.md")

    index = BM25Index(k1=1.5, b=0.75)
    index.build([chunk_a, chunk_b, chunk_c])

    results = index.search("start openai server", k=3)
    assert results == [chunk_a, chunk_c, chunk_b]

    assert manual_bm25_score(index, "start openai server", 0) == pytest.approx(
        1.787, abs=1e-3)
    assert manual_bm25_score(index, "start openai server", 1) == pytest.approx(
        0.470, abs=1e-3)
    assert manual_bm25_score(index, "start openai server", 2) == pytest.approx(
        0.508, abs=1e-3)


def test_rare_term_beats_common_term() -> None:
    """A chunk matching a rare token outranks one matching a common token."""
    common = make_chunk("server config option", "1.md")
    also_common = make_chunk("server startup flag", "2.md")
    rare = make_chunk("quantization awq method", "3.md")

    index = BM25Index()
    index.build([common, also_common, rare])

    results = index.search("server awq", k=1)
    assert results == [rare]


def test_shorter_chunk_beats_longer_chunk_with_same_match() -> None:
    """With b > 0, a concise chunk outranks a bloated one for the same
    match."""
    short_chunk = make_chunk("lora configuration", "short.md")
    long_chunk = make_chunk(
        "lora " + "unrelated filler words " * 20, "long.md"
    )

    index = BM25Index(k1=1.5, b=0.75)
    index.build([long_chunk, short_chunk])

    assert index.search("lora", k=1) == [short_chunk]


# ---------------------------------------------------------------------------
# Persistence: save and load
# ---------------------------------------------------------------------------

def test_save_and_load_preserves_index_and_results(tmp_path: Path) -> None:
    """Saving and loading from disk produces identical search results."""
    chunks = [
        make_chunk("start the openai server with vllm serve", "a.md"),
        make_chunk("configure lora adapters for the server", "b.md"),
        make_chunk("openai client example with tools", "c.md"),
    ]
    index = BM25Index()
    index.build(chunks)

    save_path = tmp_path / "nested" / "index.pkl"
    index.save(save_path)
    assert save_path.exists()

    loaded = BM25Index.load(save_path)
    assert loaded.N == index.N
    assert loaded.avgdl == index.avgdl
    assert loaded.search("start openai server", k=3) == index.search(
        "start openai server", k=3
    )


def test_load_invalid_object_raises_value_error(tmp_path: Path) -> None:
    """Loading a pickle file that is not a BM25Index raises ValueError."""
    import pickle

    bad_file = tmp_path / "not_an_index.pkl"
    with open(bad_file, "wb") as f:
        pickle.dump({"not": "an index"}, f)

    with pytest.raises(ValueError):
        BM25Index.load(bad_file)


# ---------------------------------------------------------------------------
# Broad sweeps: fixture file, random chunks, and real vLLM corpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FIXTURE.exists(), reason="tests/sample_bm25.md")
def test_fixture_file_retrieval() -> None:
    """Chunks from the fixture file retrieve the right section per query."""
    text = FIXTURE.read_text(encoding="utf-8")
    chunks = chunk_markdown(text, "tests/sample_bm25.md", max_size=200)
    index = BM25Index()
    index.build(chunks)

    top_lora = index.search("how to enable lora adapters", k=1)[0]
    assert "LoRA" in top_lora.text

    top_cache = index.search("prefix caching kv blocks", k=1)[0]
    assert "Prefix Caching" in top_cache.text


def test_random_corpus_invariants() -> None:
    """Randomly generated chunks index and search without errors."""
    rng = random.Random(1234)
    vocab = ["vllm", "openai", "lora", "cache", "server", "model", "token",
             "gpu"]
    chunks = []
    for i in range(50):
        words = [rng.choice(vocab) for _ in range(rng.randint(3, 25))]
        chunks.append(make_chunk(" ".join(words), f"file_{i}.md"))

    index = BM25Index()
    index.build(chunks)
    assert index.N == 50

    for _ in range(30):
        query = " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 4)))
        results = index.search(query, k=5)
        assert len(results) <= 5
        assert len({id(c) for c in results}) == len(results)


@pytest.mark.skipif(not CORPUS.exists(), reason="data/raw not available")
def test_real_vllm_corpus_subset_indexes_and_retrieves(tmp_path: Path) -> None:
    """Chunking, indexing, saving, loading, and searching real vLLM files
    works."""
    chunks: list[Chunk] = []
    md_files = sorted(CORPUS.rglob("*.md"))[:40]
    py_files = sorted(CORPUS.rglob("*.py"))[:40]

    for path in md_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT).as_posix()
        chunks.extend(chunk_markdown(text, rel, max_size=1000))

    for path in py_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT).as_posix()
        chunks.extend(chunk_python(text, rel, max_size=1000))

    assert len(chunks) > 0
    index = BM25Index()
    index.build(chunks)

    index_file = tmp_path / "vllm_subset.pkl"
    index.save(index_file)
    loaded = BM25Index.load(index_file)

    results = loaded.search("How to configure the OpenAI server?", k=5)
    assert 1 <= len(results) <= 5
    for chunk in results:
        assert chunk.file_path.startswith("data/raw/vllm-0.10.1/")
        assert len(chunk.text) <= 1000
