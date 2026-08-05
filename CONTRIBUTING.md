# Contributing to Lisan

## Before you write code

1. Read **[docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)** — especially §3 (concepts),
   §6 (file-by-file order), and §13 (how to add a feature).
2. Run the smoke script so you know your machine is healthy:

   ```bash
   chmod +x scripts/*.sh
   ./scripts/smoke.sh
   ```

## Rules of the road

- **Provenance** — new analytical fields are `Attributed[value, Evidence]`.
- **Degrade, don't invent** — optional stages warn and continue; never fabricate morphology or glosses.
- **Keep translation layers separate** — literal / natural / context.
- **Default tests stay offline** — use `llm.provider=null`; mark real LLM tests with `requires_llm`.
- **Mirror types** — if you change `src/lisan/domain/`, update `apps/web/src/lib/types.ts`.

## Dev loop

```bash
# API
./scripts/dev.sh

# API + hot UI
DEV_WEB=1 ./scripts/dev.sh

# Static UI for single-process serve
./scripts/build-web.sh && lisan serve
```

## Pull requests

- Keep PRs focused (one concern).
- Include / update tests for deterministic behaviour.
- Do not commit `.env`, `data/`, model weights, or secrets.

## License

Apache-2.0. Read [docs/licensing.md](docs/licensing.md) before adding
dependencies (especially anything GPL or NC).
