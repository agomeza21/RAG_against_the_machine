#!/usr/bin/env bash
# Compara presupuestos de contexto: tiempo y respuestas con las mismas 5 preguntas.
cd "$(dirname "$0")/.." || exit 1
TIMEFORMAT='  -> tiempo real: %R s'
S=data/output/search_results/UnansweredQuestions

for ds in docs code; do
  if [ ! -f /tmp/mini_${ds}.json ]; then
    uv run python - <<PY
import json
d = json.load(open("$S/dataset_${ds}_public.json"))
d["search_results"] = d["search_results"][:5]
json.dump(d, open("/tmp/mini_${ds}.json", "w"))
PY
  fi
done

for budget in 2000 1200; do
  for ds in docs code; do
    echo
    echo "=== max_context_tokens=$budget | 5 preguntas de $ds"
    time uv run python -m src answer_dataset --student_search_results_path /tmp/mini_${ds}.json --save_directory /tmp/mini_answers_$budget --max_context_tokens $budget 2>/dev/null
    uv run python - <<PY
import json
for r in json.load(open("/tmp/mini_answers_$budget/mini_${ds}.json"))["search_results"]:
    print("Q:", r["question"])
    print("A:", r["answer"])
    print()
PY
  done
done