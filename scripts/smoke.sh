#!/usr/bin/env bash
# Fast local smoke: doctor + unit/integration tests + text analyze --no-llm.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LISAN="${ROOT}/.venv/bin/lisan"
PYTEST="${ROOT}/.venv/bin/pytest"

if [[ ! -x "$LISAN" ]]; then
  echo "Missing $LISAN — create a venv and: pip install -e '.[all,dev]'" >&2
  exit 1
fi

echo "==> doctor"
# Doctor exits non-zero when optional extras (asr, download) are missing.
# That is informative, not a hard smoke failure — analysis --no-llm still works.
set +e
"$LISAN" doctor
set -e

echo "==> pytest (default hermetic suite)"
"$PYTEST" tests/ -q --tb=line

echo "==> analyze example (no LLM)"
"$LISAN" analyze \
  --file examples/text/ayah.txt \
  -l ar \
  --no-llm \
  -f markdown \
  -o /tmp/lisan-smoke.md

echo "==> ok — wrote /tmp/lisan-smoke.md"
head -20 /tmp/lisan-smoke.md
