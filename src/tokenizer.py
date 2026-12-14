import re


def _split_camel_case(word: str) -> list[str]:
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    return spaced.lower().split()


def stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[:-len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    extra_tokens: list[str] = []

    for word in re.findall(r"[a-zA-Z0-9_]+", text):
        lower_word = word.lower()
        if "_" in word:
            extra_tokens.append(lower_word)
        else:
            parts = _split_camel_case(word)
            if len(parts) > 1:
                extra_tokens.append(lower_word)

    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text) + extra_tokens
    return [stem(token) for token in tokens]
