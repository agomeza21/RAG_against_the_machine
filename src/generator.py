import torch
from src.models import MinimalSource
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a technical assistant answering questions about vLLM. "
    "Answer ONLY using the provided context. "
    "Use the exact identifiers, parameter names, flags, values and "
    "commands that appear in the context, written exactly as they "
    "appear. Never shorten a command or code with '...': copy it in "
    "full. "
    "If the context does not contain the answer, reply: "
    "'I do not have enough information in the provided context to answer "
    "this.' Answer in one to three sentences."
)


def read_source_snippet(source: MinimalSource) -> str:
    try:
        with open(
            source.file_path, "r", encoding="utf-8", errors="ignore"
                ) as f:
            text = f.read()
    except OSError:
        return ""
    return text[source.first_character_index:source.last_character_index]


class AnswerGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B",
                 max_context_tokens: int = 3000,
                 max_new_tokens: int = 200) -> None:
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32)

    def _format_messages(self, question: str, blocks: list[str]) -> str:
        context_str = "\n\n".join(blocks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\nQuestion: {question}",
            },
        ]
        raw_result = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(raw_result, str):
            raise ValueError("Unexpected chat template output type")
        return raw_result

    def _build_prompt(self, question: str, sources: list[MinimalSource]
                      ) -> str:
        blocks: list[str] = []
        for idx, src in enumerate(sources, start=1):
            snippet = read_source_snippet(src)
            if snippet.strip():
                blocks.append(f"[{idx}] ({src.file_path})\n{snippet}")

        if not blocks:
            return self._format_messages(question, ["(No context available)"])

        prompt = self._format_messages(question, blocks)
        while (len(self.tokenizer.encode(prompt)) > self.max_context_tokens
               and len(blocks) > 1):
            blocks.pop()
            prompt = self._format_messages(question, blocks)

        return prompt

    def generate_answer(self, question: str, sources: list[MinimalSource]
                        ) -> str:
        if not sources:
            return (
                "I do not have enough information in the provided context "
                "to answer this."
            )

        prompt = self._build_prompt(question, sources)
        inputs = self.tokenizer([prompt], return_tensors="pt")
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
        decoded = self.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        )
        if not isinstance(decoded, str):
            return ""
        return decoded.strip()
