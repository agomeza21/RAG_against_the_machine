# Serving OpenAI Models

To launch an OpenAI compatible server in vLLM, run `vllm serve`.

# Enabling LoRA Adapters

You can enable LoRA support with `--enable-lora` and configure `max_loras`.

# Prefix Caching

Automatic prefix caching (`enable_prefix_caching`) reuses KV cache blocks across requests.
