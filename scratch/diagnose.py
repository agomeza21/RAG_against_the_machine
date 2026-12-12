"""Where is the gold source in our ranking? (docs and code datasets)"""
import json
from collections import Counter

S = "data/output/search_results/UnansweredQuestions"
A = "data/datasets/AnsweredQuestions"
THRESHOLD = 0.05


def iou(a: dict, b: dict) -> float:
    inter = max(0, min(a["last_character_index"], b["last_character_index"])
                - max(a["first_character_index"], b["first_character_index"]))
    if inter == 0:
        return 0.0
    len_a = a["last_character_index"] - a["first_character_index"]
    len_b = b["last_character_index"] - b["first_character_index"]
    return inter / (len_a + len_b - inter)


def gold_rank(retrieved: list, gold: dict) -> int | None:
    for pos, src in enumerate(retrieved, start=1):
        if src["file_path"] == gold["file_path"] and iou(src, gold) > THRESHOLD:
            return pos
    return None


def short(path: str) -> str:
    return path.split("vllm-0.10.1/")[-1]


def analyse(name: str) -> None:
    with open(f"{S}/dataset_{name}_public.json", encoding="utf-8") as f:
        results = json.load(f)["search_results"]
    with open(f"{A}/dataset_{name}_public.json", encoding="utf-8") as f:
        gold_by_id = {q["question_id"]: q for q in json.load(f)["rag_questions"]}

    buckets: Counter = Counter()
    failures = []
    first_rows = []
    for index, result in enumerate(results):
        question = gold_by_id[result["question_id"]]
        gold = question["sources"][0]
        retrieved = result["retrieved_sources"]
        rank = gold_rank(retrieved, gold)
        if rank is None:
            same_file = any(s["file_path"] == gold["file_path"] for s in retrieved)
            label = "no (mismo fichero, otra zona)" if same_file else "no (fichero ausente)"
        elif rank <= 5:
            label = str(rank)
        else:
            label = "6-10"
        buckets[label] += 1
        if index < 5:
            first_rows.append((index + 1, rank, question["question"]))
        if rank is None or rank > 5:
            failures.append((question["question"], gold, retrieved, label))

    print(f"\n######## {name}: posicion de la fuente correcta ########")
    for label in ["1", "2", "3", "4", "5", "6-10", "no (mismo fichero, otra zona)", "no (fichero ausente)"]:
        print(f"  {label:32s} {buckets.get(label, 0)}")
    print("\n  Primeras 5 preguntas (las que contestaste con el modelo):")
    for number, rank, text in first_rows:
        print(f"   #{number} posicion={rank}  {text[:70]}")
    print(f"\n  Fallos en el top-5: {len(failures)}")
    for text, gold, retrieved, label in failures[:12]:
        print(f"   - [{label}] {text[:80]}")
        print(f"       correcta: {short(gold['file_path'])} "
              f"[{gold['first_character_index']}:{gold['last_character_index']}]")
        for s in retrieved[:2]:
            print(f"       top: {short(s['file_path'])} "
                  f"[{s['first_character_index']}:{s['last_character_index']}]")


if __name__ == "__main__":
    analyse("docs")
    analyse("code")