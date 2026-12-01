import re


def tokenize(text: str) -> list[str]:
    snake_tokens: list[str] = []
    for word in re.findall(r"[a-zA-Z0-9_]+", text.lower()):
        if "_" in word:
            snake_tokens.append(word)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = text.lower()
    return re.findall(r"[a-z0-9]+", text) + snake_tokens
