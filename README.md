# Lisan

Turn spoken Arabic (and other languages) into a structured, line-by-line
language-learning document. Local-first, CPU-first.

## Documentation

**Start here:** [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) — complete
architecture, concepts, file-by-file reading order, and how to test everything.

| Doc | Topic |
|-----|--------|
| [docs/README.md](docs/README.md) | Docs index |
| [docs/licensing.md](docs/licensing.md) | License boundaries |
| [docs/providers.md](docs/providers.md) | Provider plugin contract |
| [apps/web/README.md](apps/web/README.md) | Web UI runbook |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[all,dev]'
lisan doctor
lisan analyze --text "وَقُل رَّبِّ زِدْنِي عِلْمًا" -l ar

# API + UI
lisan serve
# optional hot UI: cd apps/web && npm install && npm run dev
```

## License

Apache-2.0. See [docs/licensing.md](docs/licensing.md) for optional extras.
