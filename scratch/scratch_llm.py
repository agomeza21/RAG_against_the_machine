from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "You are a technical assistant answering questions about vLLM. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, reply: "
    "'I do not have enough information in the provided context "
    "to answer this.' "
    "Be concise and accurate."
)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")


def ask(question: str, context_blocks: list[tuple[str, str]]) -> str:
    formatted_chunks: list[str] = []
    for idx, (path, text) in enumerate(context_blocks, start=1):
        formatted_chunks.append(f"[{idx}] ({path})\n{text}")
    context_str = "\n\n".join(formatted_chunks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context_str}\n\nQuestion: {question}",
        }
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    inputs = tokenizer([prompt], return_tensors="pt")

    generated_ids = model.generate(**inputs, max_new_tokens=120,
                                   do_sample=False, temperature=None,
                                   top_p=None, top_k=None)

    new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


sample_context = [
    (
        "data/raw/vllm-0.10.1/docs/design/paged_attention.md",
        "vLLM uses PagedAttention to manage KV cache memory efficiently "
        "by partitioning the KV cache into fixed-size blocks.",
    )
]

print("--- Pregunta 1 (en contexto) ---")
print(ask("What mechanism does vLLM use to manage KV cache memory?",
          sample_context))

print("\n--- Pregunta 2 (fuera de contexto) ---")
print(ask("What is the default HTTP port of vLLM?", sample_context))
