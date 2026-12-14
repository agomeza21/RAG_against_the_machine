"""Experimento 2: stemming y contexto de encabezados (no se entrega)."""
import re
import sys
import time
from pathlib import Path
import src.bm25 as bm25_mod
from src.bm25 import BM25Index, tokenize
from src.models import Chunk, RagDataset
from scripts.tune import (DATASETS, INDEX, recall, short_path)

PATH_W = 2
_orig_tokenize = bm25_mod.tokenize


def stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 2 and tok.endswith(suf):
            return tok[:-len(suf)]
    return tok


def stemmed_tokenize(text: str) -> list[str]:
    return [stem(t) for t in _orig_tokenize(text)]


def headings_of(text: str) -> list[tuple[int, int, str]]:
    """(offset, nivel, titulo) de cada encabezado fuera de
    bloques de codigo."""
    out: list[tuple[int, int, str]] = []
    fence = False
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence:
            m = re.match(r"^(#{1,6}) (.+)$", line)
            if m:
                out.append((pos, len(m.group(1)), m.group(2).strip()))
        pos += len(line) + 1
    return out


def breadcrumb(heads: list[tuple[int, int, str]], start: int) -> str:
    stack: list[tuple[int, str]] = []
    for off, level, title in heads:
        if off > start:
            break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return " ".join(t for _, t in stack)


def enrich(chunks: list[Chunk], head_w: int) -> list[Chunk]:
    cache: dict[str, list[tuple[int, int, str]]] = {}
    out: list[Chunk] = []
    for c in chunks:
        prefix = (short_path(c.file_path) + "\n") * PATH_W
        if head_w and c.file_path.endswith(".md"):
            if c.file_path not in cache:
                try:
                    cache[c.file_path] = headings_of(Path(c.file_path)
                                                     .read_text("utf-8"))
                except OSError:
                    cache[c.file_path] = []
            prefix += (breadcrumb(cache[c.file_path],
                                  c.first_character_index) + "\n") * head_w
        out.append(Chunk(file_path=c.file_path,
                         first_character_index=c.first_character_index,
                         last_character_index=c.last_character_index,
                         text=prefix + c.text))
    return out


def main() -> None:
    base = BM25Index.load(Path(INDEX)).chunks
    datasets = {n: RagDataset.model_validate_json(
        Path(p).read_text(encoding="utf-8"))
        for n, p in DATASETS.items() if Path(p).exists()}
    if not datasets:
        sys.exit("No encuentro datasets AnsweredQuestions publicos")
    print(f"{'stem':>4} {'head_w':>6} | "
          + " ".join(f"{n:>6}" for n in datasets))
    for use_stem in (0, 1):
        bm25_mod.tokenize = stemmed_tokenize if use_stem else _orig_tokenize
        for head_w in (0, 1, 2):
            t = time.time()
            idx = BM25Index()
            idx.build(enrich(base, head_w), show_progress=False)
            scores = [recall(idx, ds) for ds in datasets.values()]
            print(f"{use_stem:>4} {head_w:>6} | "
                  + " ".join(f"{s:6.3f}" for s in scores)
                  + f"   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
