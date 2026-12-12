#!/usr/bin/env bash
# Informe del modelo: velocidad y calidad de las respuestas.
cd "$(dirname "$0")/.." || exit 1
TIMEFORMAT='  -> tiempo real: %R s'
S=data/output/search_results/UnansweredQuestions

echo "=== Calentamiento (la primera vez descarga el modelo)"
uv run python -m src answer "What is vLLM?" --k 3 > /dev/null 2>&1

echo "=== answer: UNA pregunta con k=5"
time uv run python -m src answer "What is the default HTTP port of the vLLM OpenAI server?" --k 5

for ds in docs code; do
  echo
  echo "=== answer_dataset: 5 preguntas de $ds"
  uv run python - <<PY
import json
d = json.load(open("$S/dataset_${ds}_public.json"))
d["search_results"] = d["search_results"][:5]
json.dump(d, open("/tmp/mini_${ds}.json", "w"))
PY
  time uv run python -m src answer_dataset --student_search_results_path /tmp/mini_${ds}.json --save_directory /tmp/mini_answers
  uv run python - <<PY
import json
for r in json.load(open("/tmp/mini_answers/mini_${ds}.json"))["search_results"]:
    print("Q:", r["question"])
    print("A:", r["answer"])
    print()
PY
done