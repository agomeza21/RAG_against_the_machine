import re

PATH_WEIGHT = 2
HEADING_WEIGHT = 1


def short_path(file_path: str) -> str:
    parts = file_path.split("/")
    if file_path.startswith("data/raw/"):
        return "/".join(parts[3:])
    return file_path


def headings_of(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    in_fence = False
    pos = 0
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence:
            match = re.match(r"^(#{1,6}) (.+)$", line)
            if match:
                out.append((pos, len(match.group(1)),
                            match.group(2).strip()))
        pos += len(line) + 1
    return out


def breadcrumb(headings: list[tuple[int, int, str]], start: int) -> str:
    stack: list[tuple[int, str]] = []
    for offset, level, title in headings:
        if offset > start:
            break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    return " ".join(title for _, title in stack)


def build_contexts(file_path: str, text: str,
                   starts: list[int]) -> list[str]:
    path_part = (short_path(file_path) + "\n") * PATH_WEIGHT
    headings = headings_of(text) if file_path.endswith(".md") else []
    contexts: list[str] = []
    for start in starts:
        context = path_part
        if headings:
            context += (breadcrumb(headings, start) + "\n") * HEADING_WEIGHT
        contexts.append(context)
    return contexts
