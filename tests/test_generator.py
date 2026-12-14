from pathlib import Path
from typing import Any

import pytest
import torch

from src.generator import AnswerGenerator, read_source_snippet
from src.models import MinimalSource


class _FakeBatch(dict[str, torch.Tensor]):
    def __init__(self, input_ids: torch.Tensor) -> None:
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return "\n".join(m["content"] for m in messages)

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def __call__(
        self, texts: list[str], return_tensors: str = "pt"
    ) -> _FakeBatch:
        token_count = len(texts[0].split())
        return _FakeBatch(torch.zeros((1, token_count), dtype=torch.long))

    def decode(
        self, token_ids: Any, skip_special_tokens: bool = True
    ) -> str:
        return "  Grounded mock answer.  "


class _FakeModel:
    def generate(self, **kwargs: Any) -> torch.Tensor:
        input_ids: torch.Tensor = kwargs["input_ids"]
        prompt_len = input_ids.shape[1]
        return torch.zeros((1, prompt_len + 4), dtype=torch.long)


def _patch_hf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.generator.AutoTokenizer.from_pretrained",
        lambda name: _FakeTokenizer(),
    )
    monkeypatch.setattr(
        "src.generator.AutoModelForCausalLM.from_pretrained",
        lambda name, **kwargs: _FakeModel(),
    )


def test_read_source_snippet_reads_exact_span_and_handles_missing(
    tmp_path: Path,
) -> None:
    """read_source_snippet returns exact character range or '' on OSError."""
    sample = tmp_path / "doc.md"
    sample.write_text("0123456789abcdef", encoding="utf-8")

    src = MinimalSource(
        file_path=str(sample),
        first_character_index=4,
        last_character_index=10,
    )
    assert read_source_snippet(src) == "456789"

    missing = MinimalSource(
        file_path=str(tmp_path / "missing.md"),
        first_character_index=0,
        last_character_index=5,
    )
    assert read_source_snippet(missing) == ""


def test_generate_answer_empty_sources_skips_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty source list returns fallback message without running
    generation."""
    _patch_hf(monkeypatch)
    generator = AnswerGenerator(model_name="fake-model")
    ans = generator.generate_answer("What is vLLM?", [])
    assert "do not have enough information" in ans


def test_build_prompt_trims_blocks_to_token_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_build_prompt drops trailing sources until prompt fits budget."""
    _patch_hf(monkeypatch)
    f1 = tmp_path / "one.md"
    f2 = tmp_path / "two.md"
    f1.write_text("first snippet words", encoding="utf-8")
    f2.write_text("second snippet " * 40, encoding="utf-8")

    s1 = MinimalSource(
        file_path=str(f1), first_character_index=0, last_character_index=19
    )
    s2 = MinimalSource(
        file_path=str(f2), first_character_index=0, last_character_index=500
    )

    generator = AnswerGenerator(model_name="fake-model", max_context_tokens=50)
    prompt = generator._build_prompt("How does it work?", [s1, s2])
    assert "first snippet words" in prompt
    assert "second snippet" not in prompt

    answer = generator.generate_answer("How does it work?", [s1, s2])
    assert answer == "Grounded mock answer."
