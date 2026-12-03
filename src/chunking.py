import re
import ast
from src.models import Chunk
from typing import NamedTuple
from collections.abc import Callable


class ParsedLine(NamedTuple):
    start: int
    end: int
    text: str
    level: int | None


def _make_chunk(text: str, file_path: str, start: int, end: int) -> Chunk:
    return Chunk(
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
        text=text[start:end]
    )


def _parse_lines(text: str) -> list[ParsedLine]:
    if not text:
        return []

    lines = []
    for line in text.split("\n"):
        lines.append(line + "\n")
    if lines[-1] == "\n":
        lines.pop()
    else:
        lines[-1] = lines[-1][:-1]

    current_offset = 0
    fence: str | None = None
    result: list[ParsedLine] = []

    for line in lines:
        start = current_offset
        end = current_offset + len(line)

        stripped = line.lstrip()
        if fence is None:
            fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
            if fence_match:
                fence = fence_match.group(1)
        elif (stripped.startswith(fence) and
              stripped.rstrip().strip(fence[0]) == ""):
            fence = None

        title_level = None
        if fence is None:
            coincidence = re.match(r"^(#{1,6}) ", line)
            if coincidence:
                title_level = len(coincidence.group(1))

        result.append(ParsedLine(start, end, line, title_level))
        current_offset = end
    return result


def _group_into_paragraphs(parsed_lines: list[ParsedLine]
                           ) -> list[list[ParsedLine]]:
    paragraphs: list[list[ParsedLine]] = []
    current_paragraph: list[ParsedLine] = []
    saw_blank_line = False

    for line in parsed_lines:
        is_blank = line.text.strip() == ""

        if is_blank:
            saw_blank_line = True
            current_paragraph.append(line)
        else:
            if saw_blank_line and current_paragraph:
                paragraphs.append(current_paragraph)
                current_paragraph = []
                saw_blank_line = False
            current_paragraph.append(line)

    if current_paragraph:
        paragraphs.append(current_paragraph)

    return paragraphs


def _chunk_by_lines(parsed_lines: list[ParsedLine], text: str,
                    file_path: str, max_size: int) -> list[Chunk]:
    chunks: list[Chunk] = []

    chunk_start: int | None = None
    chunk_end: int | None = None

    for line in parsed_lines:
        line_length = line.end - line.start

        if line_length > max_size:
            if chunk_start is not None and chunk_end is not None:
                chunks.append(
                    _make_chunk(text, file_path, chunk_start, chunk_end)
                )
                chunk_start = None
                chunk_end = None

            for cut_start in range(line.start, line.end, max_size):
                cut_end = min(cut_start + max_size, line.end)
                chunks.append(_make_chunk(text, file_path, cut_start, cut_end))
            continue

        if chunk_start is None or chunk_end is None:
            chunk_start = line.start
            chunk_end = line.end
        elif line.end - chunk_start <= max_size:
            chunk_end = line.end
        else:
            chunks.append(_make_chunk(text, file_path, chunk_start, chunk_end))
            chunk_start = line.start
            chunk_end = line.end

    if chunk_start is not None and chunk_end is not None:
        chunks.append(_make_chunk(text, file_path, chunk_start, chunk_end))

    return chunks


def _chunk_by_blocks(blocks: list[list[ParsedLine]], text: str,
                     file_path: str, max_size: int,
                     split_oversized: Callable[
                         [list[ParsedLine], str, str, int], list[Chunk]
                     ] = _chunk_by_lines) -> list[Chunk]:

    chunks: list[Chunk] = []

    chunk_start: int | None = None
    chunk_end: int | None = None

    for block_lines in blocks:
        block_start = block_lines[0].start
        block_end = block_lines[-1].end
        block_length = block_end - block_start

        if block_length > max_size:
            if chunk_start is not None and chunk_end is not None:
                chunks.append(
                    _make_chunk(text, file_path, chunk_start, chunk_end)
                )
                chunk_start = None
                chunk_end = None
            chunks.extend(split_oversized(block_lines, text, file_path,
                                          max_size))
            continue

        if chunk_start is None or chunk_end is None:
            chunk_start = block_start
            chunk_end = block_end
        elif block_end - chunk_start <= max_size:
            chunk_end = block_end
        else:
            chunks.append(_make_chunk(text, file_path, chunk_start, chunk_end))
            chunk_start = block_start
            chunk_end = block_end

    if chunk_start is not None and chunk_end is not None:
        chunks.append(_make_chunk(text, file_path, chunk_start, chunk_end))

    return chunks


def _chunk_by_paragraphs(parsed_lines: list[ParsedLine], text: str,
                         file_path: str, max_size: int) -> list[Chunk]:
    paragraphs = _group_into_paragraphs(parsed_lines)
    return _chunk_by_blocks(paragraphs, text, file_path, max_size)


def _chunk_by_headings(parsed_lines: list[ParsedLine], text: str,
                       file_path: str, max_size: int,
                       min_heading_level: int = 1) -> list[Chunk]:
    if not parsed_lines:
        return []

    start = parsed_lines[0].start
    end = parsed_lines[-1].end
    length = end - start

    if length <= max_size:
        return [_make_chunk(text, file_path, start, end)]

    levels: list[int] = []
    for line in parsed_lines:
        if line.level is not None and line.level >= min_heading_level:
            levels.append(line.level)

    if levels:
        target_level = min(levels)
        sections: list[list[ParsedLine]] = []
        current_section: list[ParsedLine] = []

        for line in parsed_lines:
            if line.level == target_level and current_section:
                sections.append(current_section)
                current_section = []
            current_section.append(line)

        if current_section:
            sections.append(current_section)

        chunks: list[Chunk] = []
        pending: list[ParsedLine] = []
        for section in sections:
            if not pending:
                pending = list(section)
            elif section[-1].end - pending[0].start <= max_size:
                pending.extend(section)
            else:
                chunks.extend(_chunk_by_headings(pending, text, file_path,
                                                 max_size, target_level + 1))
                pending = list(section)

        if pending:
            chunks.extend(_chunk_by_headings(pending, text, file_path,
                                             max_size, target_level + 1))
        return chunks
    return _chunk_by_paragraphs(parsed_lines, text, file_path, max_size)


def chunk_markdown(text: str, file_path: str, max_size: int) -> list[Chunk]:
    if max_size <= 0:
        raise ValueError(f"max_size must be positive, got {max_size}")
    if not text:
        return []
    parsed_lines = _parse_lines(text)
    return _chunk_by_headings(parsed_lines, text, file_path, max_size)


def _group_into_python_blocks(
        parsed_lines: list[ParsedLine], tree: ast.Module
        ) -> list[list[ParsedLine]]:
    if not parsed_lines:
        return []

    if not tree.body:
        return [parsed_lines]

    cut_index: list[int] = []
    for node in tree.body:
        if hasattr(node, "decorator_list") and node.decorator_list:
            initial_index = node.decorator_list[0].lineno - 1
        else:
            initial_index = node.lineno - 1

        while (initial_index > 0 and
               parsed_lines[initial_index - 1].text.lstrip().startswith("#")):
            initial_index -= 1

        if not cut_index:
            cut_index.append(0)
        elif initial_index > cut_index[-1]:
            cut_index.append(initial_index)

    blocks = []
    for i in range(len(cut_index)):
        start = cut_index[i]
        if i + 1 < len(cut_index):
            end = cut_index[i + 1]
        else:
            end = len(parsed_lines)
        blocks.append(parsed_lines[start:end])

    return blocks


def _split_oversized_python_block(block_lines: list[ParsedLine], text: str,
                                  file_path: str, max_size: int
                                  ) -> list[Chunk]:
    block_text = text[block_lines[0].start:block_lines[-1].end]
    try:
        sub_tree = ast.parse(block_text)
    except SyntaxError:
        return _chunk_by_lines(block_lines, text, file_path, max_size)

    if len(sub_tree.body) == 1 and isinstance(sub_tree.body[0], ast.ClassDef):
        class_node = sub_tree.body[0]
        if class_node.body:
            cut_index: list[int] = [0]
            for member in class_node.body:
                if hasattr(member, "decorator_list") and member.decorator_list:
                    idx = member.decorator_list[0].lineno - 1
                else:
                    idx = member.lineno - 1

                while (idx > 0 and
                       block_lines[idx - 1].text.lstrip().startswith("#")):
                    idx -= 1

                if idx > cut_index[-1]:
                    cut_index.append(idx)

            if len(cut_index) > 1:
                sub_blocks: list[list[ParsedLine]] = []
                for i in range(len(cut_index)):
                    s = cut_index[i]
                    if i + 1 < len(cut_index):
                        e = cut_index[i + 1]
                    else:
                        e = len(block_lines)
                    sub_blocks.append(block_lines[s:e])
                return _chunk_by_blocks(sub_blocks, text, file_path, max_size)

    return _chunk_by_lines(block_lines, text, file_path, max_size)


def chunk_python(text: str, file_path: str, max_size: int) -> list[Chunk]:
    if max_size <= 0:
        raise ValueError(f"max_size must be positive, got {max_size}")
    if not text:
        return []

    parsed_lines = _parse_lines(text)

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _chunk_by_paragraphs(parsed_lines, text, file_path, max_size)

    blocks = _group_into_python_blocks(parsed_lines, tree)
    return _chunk_by_blocks(blocks, text, file_path, max_size,
                            _split_oversized_python_block)


def chunk_text(text: str, file_path: str, max_size: int) -> list[Chunk]:
    if max_size <= 0:
        raise ValueError(f"max_size must be positive, got {max_size}")
    if not text:
        return []
    parsed_lines = _parse_lines(text)
    return _chunk_by_paragraphs(parsed_lines, text, file_path, max_size)


def chunk_file(text: str, file_path: str, max_size: int) -> list[Chunk]:
    if file_path.endswith(".py"):
        return chunk_python(text, file_path, max_size)
    if file_path.endswith(".md"):
        return chunk_markdown(text, file_path, max_size)
    return chunk_text(text, file_path, max_size)
