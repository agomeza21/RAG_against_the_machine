import re
import ast
from src.models import Chunk


def _parse_lines(text: str) -> list[tuple[int, int, str, int | None]]:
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
    in_code_block = False
    result = []

    for line in lines:
        start = current_offset
        end = current_offset + len(line)

        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block

        title_level = None
        if not in_code_block:
            coincidence = re.match(r"^(#{1,6}) ", line)
            if coincidence:
                title_level = len(coincidence.group(1))

        result.append((start, end, line, title_level))
        current_offset = end
    return result


def _group_into_paragraphs(parsed_lines: list[tuple[int, int, str, int | None]]
                           ) -> list[list[tuple[int, int, str, int | None]]]:
    paragraphs = []
    current_paragraph = []
    saw_blank_line = False

    for line in parsed_lines:
        line_text = line[2]
        is_blank = line_text.strip() == ""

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


def _chunk_by_lines(parsed_lines: list[tuple[int, int, str, int | None]],
                    text: str, file_path: str, max_size: int) -> list[Chunk]:
    chunks: list[Chunk] = []

    chunk_start: int | None = None
    chunk_end: int | None = None

    for line in parsed_lines:
        line_start = line[0]
        line_end = line[1]
        line_length = line_end - line_start

        if line_length > max_size:
            if chunk_start is not None and chunk_end is not None:
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        first_character_index=chunk_start,
                        last_character_index=chunk_end,
                        text=text[chunk_start:chunk_end],
                    )
                )
                chunk_start = None
                chunk_end = None

            for cut_start in range(line_start, line_end, max_size):
                cut_end = min(cut_start + max_size, line_end)
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        first_character_index=cut_start,
                        last_character_index=cut_end,
                        text=text[cut_start:cut_end],
                    )
                )
            continue

        if chunk_start is None or chunk_end is None:
            chunk_start = line_start
            chunk_end = line_end
        elif line_end - chunk_start <= max_size:
            chunk_end = line_end
        else:
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=chunk_start,
                    last_character_index=chunk_end,
                    text=text[chunk_start:chunk_end],
                )
            )
            chunk_start = line_start
            chunk_end = line_end

    if chunk_start is not None and chunk_end is not None:
        chunks.append(
            Chunk(
                file_path=file_path,
                first_character_index=chunk_start,
                last_character_index=chunk_end,
                text=text[chunk_start:chunk_end],
            )
        )

    return chunks


def _chunk_by_blocks(blocks: list[list[tuple[int, int, str, int | None]]],
                     text: str, file_path: str, max_size: int) -> list[Chunk]:
    chunks: list[Chunk] = []

    chunk_start: int | None = None
    chunk_end: int | None = None

    for block_lines in blocks:
        block_start = block_lines[0][0]
        block_end = block_lines[-1][1]
        block_length = block_end - block_start

        if block_length > max_size:
            if chunk_start is not None and chunk_end is not None:
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        first_character_index=chunk_start,
                        last_character_index=chunk_end,
                        text=text[chunk_start:chunk_end]
                    )
                )
                chunk_start = None
                chunk_end = None
            chunks.extend(_chunk_by_lines(block_lines, text, file_path,
                                          max_size))
            continue

        if chunk_start is None or chunk_end is None:
            chunk_start = block_start
            chunk_end = block_end
        elif block_end - chunk_start <= max_size:
            chunk_end = block_end
        else:
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=chunk_start,
                    last_character_index=chunk_end,
                    text=text[chunk_start:chunk_end],
                )
            )
            chunk_start = block_start
            chunk_end = block_end

    if chunk_start is not None and chunk_end is not None:
        chunks.append(
            Chunk(
                file_path=file_path,
                first_character_index=chunk_start,
                last_character_index=chunk_end,
                text=text[chunk_start:chunk_end],
            )
        )

    return chunks


def _chunk_by_paragraphs(parsed_lines: list[tuple[int, int, str, int | None]],
                         text: str, file_path: str, max_size: int
                         ) -> list[Chunk]:
    paragraphs = _group_into_paragraphs(parsed_lines)
    return _chunk_by_blocks(paragraphs, text, file_path, max_size)


def _chunk_by_headings(parsed_lines: list[tuple[int, int, str, int | None]],
                       text: str, file_path: str, max_size: int,
                       min_heading_level: int = 1) -> list[Chunk]:
    if not parsed_lines:
        return []

    start = parsed_lines[0][0]
    end = parsed_lines[-1][1]
    length = end - start

    if length <= max_size:
        return [
            Chunk(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end,
                text=text[start:end],
            )
        ]

    levels: list[int] = []
    for line in parsed_lines:
        if line[3] is not None and line[3] >= min_heading_level:
            levels.append(line[3])

    if levels:
        target_level = min(levels)
        sections: list[list[tuple[int, int, str, int | None]]] = []
        current_section: list[tuple[int, int, str, int | None]] = []

        for line in parsed_lines:
            if line[3] == target_level and current_section:
                sections.append(current_section)
                current_section = []
            current_section.append(line)

        if current_section:
            sections.append(current_section)

        chunks = []
        for section in sections:
            chunks.extend(_chunk_by_headings(section, text, file_path,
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
        parsed_lines: list[tuple[int, int, str, int | None]],
        tree: ast.Module
        ) -> list[list[tuple[int, int, str, int | None]]]:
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
               parsed_lines[initial_index - 1][2].lstrip().startswith("#")):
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
    return _chunk_by_blocks(blocks, text, file_path, max_size)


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
