from pathlib import Path
from src.chunking import chunk_markdown


file_path = Path(
    __file__).resolve().parent.parent / "tests" / "test_chunking.md"

text = file_path.read_text(encoding="utf-8")
chunks = chunk_markdown(text, str(file_path), max_size=20)

assert "".join(c.text for c in chunks) == text
for c in chunks:
    assert c.text == text[c.first_character_index:c.last_character_index]
    assert len(c.text) <= 500

print(f"OK: {len(chunks)} chunks generados correctamente.")
