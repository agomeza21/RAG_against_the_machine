"""Comprueba si los fragmentos recuperados contienen la clave de la respuesta.

No carga el modelo: solo lee los resultados de busqueda y los ficheros.

Uso (desde la raiz del repo):
    uv run python scratch/check_keywords.py
"""
import json
from pathlib import Path

SEARCH_DIR = Path("data/output/search_results/UnansweredQuestions")

# (dataset, numero de pregunta empezando en 1, palabra clave de la respuesta)
CHECKS = [
    ("code", 3, "skip_sampler_cpu_output"),
    ("code", 5, "enable_prompt_embeds"),
    ("docs", 2, "add_bos_token"),
]

BUDGETS = (3000, 2000, 1200)
CHARS_PER_TOKEN = 3.5  # estimacion aproximada
PROMPT_OVERHEAD_TOKENS = 120  # system prompt + pregunta + plantilla


def read_snippet(source: dict) -> str:
    """Lee el texto de una fuente igual que src.generator.read_source_snippet."""
    try:
        with open(source["file_path"], "r", encoding="utf-8",
                  errors="ignore") as f:
            text = f.read()
    except OSError:
        return ""
    return text[source["first_character_index"]:
                source["last_character_index"]]


def short(path: str) -> str:
    """Quita el prefijo comun de la ruta para que se lea mejor."""
    return path.split("vllm-0.10.1/")[-1]


def context_around(snippet: str, keyword: str, width: int = 70) -> str:
    """Devuelve el trozo de texto que rodea a la primera aparicion."""
    index = snippet.find(keyword)
    start = max(0, index - width)
    end = min(len(snippet), index + len(keyword) + width)
    return snippet[start:end].replace("\n", " ")


def check(dataset: str, number: int, keyword: str) -> None:
    """Analiza una pregunta: que fragmentos entran y si tienen la clave."""
    path = SEARCH_DIR / f"dataset_{dataset}_public.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            results = json.load(f)["search_results"]
        item = results[number - 1]
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"No puedo leer {path} pregunta {number}: {exc}")
        return

    print("=" * 72)
    print(f"{dataset} #{number}: {item['question']}")
    print(f"Palabra clave: {keyword}")
    print("-" * 72)

    cumulative = float(PROMPT_OVERHEAD_TOKENS)
    found_positions: list[int] = []
    for position, source in enumerate(item["retrieved_sources"], start=1):
        snippet = read_snippet(source)
        if not snippet.strip():
            print(f"  {position:2d}  (vacio, el generador lo salta)")
            continue

        cumulative += len(snippet) / CHARS_PER_TOKEN
        found = keyword in snippet
        if found:
            found_positions.append(position)
        fits = [str(b) for b in BUDGETS if cumulative <= b]
        fits_text = "entra con " + ",".join(fits) if fits else "no entra"
        mark = "SI " if found else "no "
        print(f"  {position:2d}  {mark} ~{int(cumulative):5d} tok  "
              f"{fits_text:24s} {short(source['file_path'])} "
              f"[{source['first_character_index']}:"
              f"{source['last_character_index']}]")
        if found:
            print(f"        ...{context_around(snippet, keyword)}...")

    if found_positions:
        print(f"\n  -> La clave aparece en la(s) posicion(es) "
              f"{found_positions}")
    else:
        print("\n  -> La clave NO aparece en ningun fragmento recuperado")


def main() -> None:
    """Ejecuta todas las comprobaciones de CHECKS."""
    for dataset, number, keyword in CHECKS:
        check(dataset, number, keyword)
    print("=" * 72)
    print("Los tokens son una estimacion (caracteres / 3.5), no exactos.")


if __name__ == "__main__":
    main()