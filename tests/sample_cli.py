# Sample module to test CLI indexing and searching

class EngineConfig:
    """Configuration for the vLLM inference engine."""

    def __init__(self, max_model_len: int = 4096) -> None:
        self.max_model_len = max_model_len


def launch_openai_server(port: int = 8000) -> str:
    """Start the OpenAI compatible API server."""
    return f"Serving on port {port}"
