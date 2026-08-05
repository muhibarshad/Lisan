# Docker

Run the Lisan **API** (and optional static UI) in a container. The default image
is CPU-oriented and local-first: media and job data live in a volume.

> Whisper model downloads and an LLM (e.g. Ollama) are **not** bundled. Point
> `LISAN_LLM__*` at a host-reachable Ollama, or set `LISAN_LLM__PROVIDER=null`.

## Quick start

```bash
# from repo root
docker compose -f docker/docker-compose.yml up --build
```

Then open:

- API docs: http://127.0.0.1:8000/docs
- UI (after building the web export into the image / volume): http://127.0.0.1:8000/

## Web UI inside the image

The multi-stage `Dockerfile` runs `npm run build` and copies `apps/web/out`
into the API image. You do **not** need to build the UI on the host first.

## Useful env overrides

```bash
LISAN_LLM__PROVIDER=null \
LISAN_STORAGE__DATA_DIR=/data \
docker compose -f docker/docker-compose.yml up
```

See [`.env.example`](../.env.example) and [docs/LEARNING_GUIDE.md](../docs/LEARNING_GUIDE.md).
