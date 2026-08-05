# Examples

Sample inputs you can feed to the CLI or UI while learning the codebase.
None of these require network access.

## Text samples

| File | Content |
|------|---------|
| [`text/ayah.txt`](./text/ayah.txt) | Brief example 1 — short Qur'anic phrase used in tests |
| [`text/student_sentence.txt`](./text/student_sentence.txt) | Brief example 2 — simple MSA sentence |

### CLI

```bash
# Deterministic half only (no LLM)
lisan analyze --file examples/text/ayah.txt -l ar --no-llm

# Full analysis (needs a configured LLM)
lisan analyze --file examples/text/ayah.txt -l ar -f markdown -o /tmp/ayah.md
```

### API

```bash
curl -s http://127.0.0.1:8000/api/jobs \
  -H 'Content-Type: application/json' \
  -d "{\"text\": $(python3 -c 'import json,pathlib; print(json.dumps(pathlib.Path("examples/text/ayah.txt").read_text()))'), \"language\": \"ar\"}"
```

### Web UI

1. `lisan serve` (and optionally `npm run dev` in `apps/web`)
2. Open the app → **Text** tab
3. Paste the contents of `text/ayah.txt`, language **Arabic** → Analyze

## Environment template

Copy [`.env.example`](../.env.example) to `.env` in the repo root and edit.
Settings load from `.env` automatically (see `lisan config`).
