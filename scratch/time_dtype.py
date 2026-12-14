"""Compara el tiempo de generacion segun el dtype con el que se carga el modelo.

Uso (desde la raiz del repo, un modo cada vez):
    uv run python scratch/time_dtype.py default
    uv run python scratch/time_dtype.py float32
"""
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
PARAGRAPH = (
    "vLLM is a fast and easy-to-use library for LLM inference and serving. "
    "It uses PagedAttention to manage the KV cache memory efficiently. "
)
QUESTION = "What does vLLM use to manage the KV cache memory?"


def main() -> None:
    """Carga el modelo en el modo pedido y mide una generacion."""
    mode = sys.argv[1] if len(sys.argv) > 1 else "default"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    start = time.time()
    if mode == "float32":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL)
    print(f"modo={mode} | dtype del modelo={model.dtype} | "
          f"hilos={torch.get_num_threads()}")
    print(f"carga: {time.time() - start:.1f} s")

    # Un contexto de unos 2000 tokens, parecido a los de answer_dataset.
    context = PARAGRAPH * 60
    messages = [
        {"role": "system", "content": "Answer using only the context."},
        {"role": "user",
         "content": f"Context:\n{context}\n\nQuestion: {QUESTION}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False)
    inputs = tokenizer([prompt], return_tensors="pt")
    print(f"tokens del prompt: {inputs.input_ids.shape[1]}")

    start = time.time()
    output = model.generate(**inputs, max_new_tokens=40, do_sample=False,
                            temperature=None, top_p=None, top_k=None)
    print(f"generacion (40 tokens como maximo): "
          f"{time.time() - start:.1f} s")

    new_tokens = output[0][inputs.input_ids.shape[1]:]
    print("respuesta:", tokenizer.decode(new_tokens,
                                         skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
