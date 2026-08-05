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
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |
| [apps/web/README.md](apps/web/README.md) | Web UI runbook |
| [examples/README.md](examples/README.md) | Sample inputs |
| [docker/README.md](docker/README.md) | Container runbook |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[all,dev]'
cp .env.example .env   # optional — edit as needed

lisan doctor
./scripts/smoke.sh

lisan analyze --file examples/text/ayah.txt -l ar

# API (+ UI after building the web export)
./scripts/build-web.sh
lisan serve
# or hot UI: DEV_WEB=1 ./scripts/dev.sh
```

## License

Apache-2.0. See [docs/licensing.md](docs/licensing.md) for optional extras.
