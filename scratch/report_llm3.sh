#!/usr/bin/env bash
# Prueba un presupuesto de contexto solo con preguntas elegidas.
# Uso: bash scratch/report_llm3.sh [max_context_tokens]   (por defecto 1200)
cd "$(dirname "$0")/.." || exit 1
TIMEFORMAT='  -> tiempo real: %R s'
BUDGET="${1:-1200}"
S=data/output/search_results/UnansweredQuestions
OUT="/tmp/sel_answers_$BUDGET"
ERR_LOG=/tmp/report_llm3_errores.log
: > "$ERR_LOG"

# dataset:indices de las preguntas (empezando en 0)
#   docs: #1 (control, bien) y #2 (comando incompleto)
#   code: #1 (control, bien), #3 y #5 (respuestas vagas)
SELECTION="docs:0,1 code:0,2,4"

for entry in $SELECTION; do
  ds="${entry%%:*}"
  idx="${entry#*:}"

  uv run python - "$S/dataset_${ds}_public.json" "/tmp/sel_${ds}.json" "$idx" <<'PY'
import json
import sys

src, dst, idx = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, encoding="utf-8") as f:
    data = json.load(f)
data["search_results"] = [data["search_results"][int(i)]
                          for i in idx.split(",")]
with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f)
PY

  echo
  echo "=== max_context_tokens=$BUDGET | $ds | preguntas (indices) $idx"
  time uv run python -m src answer_dataset \
      --student_search_results_path "/tmp/sel_${ds}.json" \
      --save_directory "$OUT" \
      --max_context_tokens "$BUDGET" 2>> "$ERR_LOG"

  uv run python - "$OUT/sel_${ds}.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    for r in json.load(f)["search_results"]:
        print("Q:", r["question"])
        print("A:", r["answer"])
        print()
PY
done