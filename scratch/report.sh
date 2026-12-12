#!/usr/bin/env bash
# Informe rapido: lint, tests, indexado, busqueda, recall y tiempos.
cd "$(dirname "$0")/.." || exit 1
TIMEFORMAT='  -> tiempo real: %R s'
U=data/datasets/UnansweredQuestions
A=data/datasets/AnsweredQuestions
S=data/output/search_results/UnansweredQuestions

section() { echo; echo "=================== $1 ==================="; }

section "0. Entorno y repo"
uv --version
git status --short | head -20
echo "--- ficheros clave versionados:"
git ls-files | grep -E "^(uv\.lock|\.gitignore|\.flake8|Makefile|pyproject\.toml|README\.md)$"
uv lock --check && echo "uv.lock al dia"

section "1. Lint"
make lint; echo "make lint -> codigo de salida $?"
make lint-strict; echo "make lint-strict -> codigo de salida $?"

section "2. Tests"
uv run pytest -q 2>&1 | tail -15

section "3. Indexado (limite: 300 s)"
time uv run python -m src index --max_chunk_size 2000
ls -la data/processed/

section "4. Una busqueda"
uv run python -m src search "How to configure the OpenAI server?" --k 5

section "5. search_dataset (100 preguntas; limite orientativo 45 s)"
for ds in docs code; do
  echo "--- $ds"
  time uv run python -m src search_dataset --dataset_path $U/dataset_${ds}_public.json --k 10 --save_directory $S
done

section "6. Tu evaluate"
for ds in docs code; do
  echo "--- $ds"
  uv run python -m src evaluate --student_search_results_path $S/dataset_${ds}_public.json --dataset_path $A/dataset_${ds}_public.json
done

section "7. Moulinette (umbral recall@5: docs 80%, code 50%)"
if [ -x ./moulinette ]; then
  for ds in docs code; do
    echo "--- $ds"
    ./moulinette evaluate_student_search_results $S/dataset_${ds}_public.json $A/dataset_${ds}_public.json --k 10 --max_context_length 2000
  done
else
  echo "No hay un ./moulinette ejecutable en la raiz del proyecto"
fi