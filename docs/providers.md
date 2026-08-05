# Provider plugin contract

Lisan talks to the outside world only through **providers** registered in a
central registry.

## Built-in flow

1. Implement a protocol from `lisan.providers.base` (e.g. `LLMProvider`).
2. Expose a factory and decorate it:

   ```python
   from lisan.providers.registry import register

   @register("llm", "my-backend")
   def create_my_backend(**kwargs):
       return MyBackend(**kwargs)
   ```

3. Select it in settings, e.g. `LISAN_LLM__PROVIDER=my-backend`.

Kinds today: `media`, `audio`, `transcription`, `morphology`,
`transliteration`, `translation`, `llm`.

## Third-party entry points

`pyproject.toml` declares:

```toml
[project.entry-points."lisan.providers"]
```

External packages can publish factories under the `lisan.providers` entry-point
group. The registry loads them lazily via `_load_entry_points()`.

## Rules for good citizens

- Prefer returning “unavailable” / empty over inventing answers.
- Attach **provenance** when producing analytical fields.
- Optional stages must **degrade** the document, not crash the job.

Deep dive: [LEARNING_GUIDE.md](./LEARNING_GUIDE.md) §3.6, §7.3, and Phase B of
the reading order.
