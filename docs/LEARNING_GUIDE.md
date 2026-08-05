# Lisan — Complete Learning Guide

This document is the single place to learn the whole project: what it is, which
technologies and concepts it uses, how the architecture fits together, which
file to read next, and how to run and test everything.

After you follow the **reading order** and run the **hands-on exercises**, you
should be able to change any layer (domain, pipeline, provider, API, or web UI)
without guessing.

---

## Table of contents

1. [What Lisan is](#1-what-lisan-is)
2. [Technologies we use](#2-technologies-we-use)
3. [Core product concepts](#3-core-product-concepts)
4. [Big-picture architecture](#4-big-picture-architecture)
5. [Repository map](#5-repository-map)
6. [File-by-file reading order](#6-file-by-file-reading-order)
7. [Deep dive: backend modules](#7-deep-dive-backend-modules)
8. [Deep dive: frontend](#8-deep-dive-frontend)
9. [Data flow walkthroughs](#9-data-flow-walkthroughs)
10. [Configuration reference](#10-configuration-reference)
11. [How to install and run](#11-how-to-install-and-run)
12. [How to test everything](#12-how-to-test-everything)
13. [How to add a feature safely](#13-how-to-add-a-feature-safely)
14. [Licensing notes](#14-licensing-notes)
15. [Glossary](#15-glossary)
16. [Self-check: do you understand it?](#16-self-check-do-you-understand-it)

---

## 1. What Lisan is

**Lisan** turns spoken (or written) Arabic into a structured **learning
document**: line by line, word by word, with grammar, roots, transliteration,
and **three separate translation layers**, each carrying **provenance** so a
learner can tell a verified fact from an AI guess.

Design goals baked into the code:

| Goal | What it means in practice |
|------|---------------------------|
| **Local-first** | Default path runs on your machine. Media and transcripts stay local unless *you* configure a remote provider. |
| **CPU-first** | Whisper via CTranslate2 int8; no GPU required. |
| **Honest degradation** | If the LLM is down you still get a transcript + morphology. Missing explanation beats a confident wrong one. |
| **Provenance everywhere** | Analytical fields are `Attributed[value, Evidence]`, not bare strings. |
| **Small core, optional heavy deps** | `pip install lisan` is light; ASR / API / CAMeL are extras. |

Primary interfaces:

- **CLI** — `lisan process`, `lisan analyze`, `lisan serve`, …
- **HTTP API** — FastAPI + SSE progress
- **Web UI** — Next.js static app talking to that API

---

## 2. Technologies we use

### Backend (Python)

| Technology | Role in Lisan |
|------------|---------------|
| **Python ≥ 3.11** | Runtime (`requires-python` in `pyproject.toml`) |
| **Pydantic v2** | Domain models + settings validation |
| **pydantic-settings** | Nested config from env / `.env` (`LISAN_*`) |
| **Typer + Rich** | CLI commands and progress UI |
| **httpx** | HTTP client for LLM / OpenAI-compatible endpoints |
| **Jinja2** | HTML export templates |
| **FastAPI + Uvicorn** | Web API (extra `api`) |
| **sse-starlette** | Server-Sent Events for live job progress |
| **SQLAlchemy 2** | SQLite job metadata store |
| **faster-whisper** | Speech-to-text (extra `asr`) |
| **ffmpeg** | System binary: extract 16 kHz mono WAV |
| **yt-dlp** | Optional URL download (extra `download`) |
| **Ollama / llama.cpp / OpenAI-compatible** | Local (or remote) LLM for glosses & insight |
| **camel-tools** | Optional morphology (extra `camel`; data is GPL — see §14) |
| **pytest + ruff + mypy** | Tests and lint (extra `dev`) |
| **Hatchling** | Build backend |

### Frontend

| Technology | Role |
|------------|------|
| **Next.js 16** (App Router) | UI framework |
| **React 19** | Components |
| **TypeScript** | Typed mirrors of Python domain |
| **Tailwind CSS 4** | Styling |
| **EventSource (SSE)** | Live progress without WebSockets |
| **Static export** (`output: "export"`) | No Next server in production; FastAPI serves `apps/web/out` |

### Deliberate non-choices

- No Redis / Celery — jobs run in an **in-process thread pool**
- No Google Fonts at build time — **system Arabic font stack** (offline builds)
- No default NLLB — CC-BY-NC; cannot ship as default in a permissive project

---

## 3. Core product concepts

Memorize these; they explain most design decisions.

### 3.1 Learning document

The artifact is a `LearningDocument`: media metadata, language info, processing
steps/warnings, optional passage insight, and a list of `Line`s. Each line has
verbatim source text, optional timing, three translation layers, and `Token`s.

### 3.2 Three translation layers (never merge them)

| Layer | Question it answers |
|-------|---------------------|
| **literal** | Word-for-word / structure-preserving sense |
| **natural** | How a fluent speaker would say it |
| **context** (mafhoom) | What it means *in this passage* |

Collapsing them is what makes ordinary MT useless for learning. The UI and
Markdown renderer keep them visually separate.

### 3.3 Provenance (`Attributed` + `Evidence`)

Every derived claim (lemma, gloss, POS, …) is:

```text
Attributed[T] = { value: T, evidence: Evidence }
Evidence = { source, certainty, score?, producer?, note?, alternatives[] }
```

**Source ranks** (strong → weak):  
`human > source > deterministic > statistical > model > unknown`

**Rules:**

1. Deterministic morphology is **never overwritten** by the LLM.
2. Model output is marked `source=model` and certainty at most `likely`.
3. The UI only flags model / uncertain values (`~` and `?`) — marking everything
   is the same as marking nothing.

### 3.4 Essential failure vs degradation

| Kind | Examples | Behavior |
|------|----------|----------|
| **Essential** | No ffmpeg, can't fetch URL, transcription fails | Job / CLI fails with a `LisanError` + **remedy** |
| **Degradation** | Ollama down, morphology skip | Stage recorded as `degraded`/`failed`, warning appended, **rest of document still produced** |

### 3.5 Local-first & offline

- Default storage: `~/.local/share/lisan` (override with `LISAN_STORAGE__DATA_DIR`)
- `LISAN_OFFLINE=true` blocks URL downloads; local files and text still work
- Prefetch Whisper: `lisan models download`

### 3.6 Provider registry

Anything that talks to the outside world (disk, ffmpeg, Whisper, LLM, …) is a
**provider** behind a protocol, registered as `@register(kind, name)`, created
via `registry.create(kind, name)`. Settings pick which name to use. Missing
optional providers degrade; they do not invent data.

---

## 4. Big-picture architecture

```text
┌─────────────┐     ┌──────────────┐     ┌────────────────────────────┐
│  Web UI     │────▶│  FastAPI     │────▶│  JobWorker (thread pool)   │
│  Next.js    │ SSE │  /api/jobs*  │     │         │                  │
│  (static)   │◀────│  JobStore    │◀────│         ▼                  │
└─────────────┘     │  SQLite+JSON │     │      Pipeline              │
                    └──────────────┘     │         │                  │
┌─────────────┐                          │    providers + languages   │
│  CLI Typer  │─────────────────────────▶│         ▼                  │
│  lisan …    │                          │   LearningDocument         │
└─────────────┘                          │         ▼                  │
                                         │   renderers (md/json/…)    │
                                         └────────────────────────────┘
```

### Pipeline stages (order)

```text
queued → fetching → extracting_audio → transcribing
      → detecting_language → normalizing → segmenting → tokenizing
      → analyzing → translating → contextualizing → summarizing
      → rendering → complete | failed
```

Text-only jobs (`analyze` / `POST /api/jobs` with `text`) skip fetch / extract /
transcribe.

### Progress

One vocabulary (`Stage`, `ProgressEvent`, `ProgressReporter`) feeds:

- CLI Rich progress bar
- API SSE stream
- Job store percent fields

Weights in `STAGE_WEIGHTS` keep the overall percentage roughly monotonic.

---

## 5. Repository map

```text
lisan/
├── pyproject.toml          # deps, extras, pytest/ruff/mypy, entrypoint
├── README.md               # short pointer into docs/
├── LICENSE                 # Apache-2.0
├── src/lisan/              # Python package
│   ├── domain/             # LearningDocument + provenance
│   ├── pipeline/           # orchestration
│   ├── providers/          # pluggable backends
│   ├── languages/          # Arabic, Urdu, Persian, generic
│   ├── config/             # Settings
│   ├── api/                # FastAPI + worker
│   ├── store/              # SQLite jobs + JSON documents
│   ├── cli/                # Typer commands
│   ├── render/             # exporters
│   ├── errors.py           # LisanError + remedies
│   └── utils/
├── apps/web/               # Next.js UI
├── tests/                  # unit + integration
├── docs/                   # you are here
├── examples/               # sample texts + how to run them
├── docker/                 # Dockerfile + compose (API + built UI)
├── scripts/                # smoke.sh, build-web.sh, dev.sh
├── .github/workflows/      # CI (pytest, ruff, web lint/build)
├── .env.example            # copy to .env
└── CONTRIBUTING.md         # PR / contrib rules
```

---

## 6. File-by-file reading order

Do this in order. Do not skip. After each block, run the suggested command.

### Phase A — Product brain (domain)

| Step | File | Why |
|------|------|-----|
| A1 | [`src/lisan/domain/provenance.py`](../src/lisan/domain/provenance.py) | `Source`, `Certainty`, `Evidence`, `Attributed` — the trust model |
| A2 | [`src/lisan/domain/models.py`](../src/lisan/domain/models.py) | `Token`, `Line`, `Translation`, `LearningDocument` |
| A3 | [`src/lisan/errors.py`](../src/lisan/errors.py) | User-facing errors with `remedy` (no bare stack traces in CLI/API) |

**Checkpoint:** Explain why a lemma from the lexicon and a gloss from a 4B model
must not look the same on screen.

### Phase B — Config & registry

| Step | File | Why |
|------|------|-----|
| B1 | [`src/lisan/config/settings.py`](../src/lisan/config/settings.py) | Nested settings, env prefix `LISAN_`, offline, storage paths |
| B2 | [`src/lisan/providers/base.py`](../src/lisan/providers/base.py) | Protocols + transport dataclasses |
| B3 | [`src/lisan/providers/registry.py`](../src/lisan/providers/registry.py) | `@register`, `create`, entry points `lisan.providers` |

**Checkpoint:** Name the seven provider *kinds* and one concrete provider for each.

### Phase C — Languages & Arabic

| Step | File | Why |
|------|------|-----|
| C1 | [`src/lisan/languages/base.py`](../src/lisan/languages/base.py) | `BaseLanguageProcessor`, tokenize + timing align |
| C2 | [`src/lisan/languages/arabic.py`](../src/lisan/languages/arabic.py) | Normalize, clitics, Arabic punctuation |
| C3 | [`src/lisan/providers/linguistics/arabic_lexicon.py`](../src/lisan/providers/linguistics/arabic_lexicon.py) | Closed-class / high-freq lexicon |
| C4 | [`src/lisan/providers/linguistics/arabic_builtin.py`](../src/lisan/providers/linguistics/arabic_builtin.py) | Default morphology (permissive) |
| C5 | [`src/lisan/providers/linguistics/translit.py`](../src/lisan/providers/linguistics/translit.py) | DIN 31635 / Buckwalter |
| C6 | [`src/lisan/providers/linguistics/camel.py`](../src/lisan/providers/linguistics/camel.py) | Optional CAMeL path |

**Hands-on:**

```bash
.venv/bin/pytest tests/unit/test_arabic.py -q
```

### Phase D — Pipeline

| Step | File | Why |
|------|------|-----|
| D1 | [`src/lisan/pipeline/events.py`](../src/lisan/pipeline/events.py) | `Stage`, weights, `ProgressReporter` |
| D2 | [`src/lisan/pipeline/segmentation.py`](../src/lisan/pipeline/segmentation.py) | ASR fragments → study lines |
| D3 | [`src/lisan/pipeline/prompts.py`](../src/lisan/pipeline/prompts.py) | LLM schemas / prompts |
| D4 | [`src/lisan/pipeline/pipeline.py`](../src/lisan/pipeline/pipeline.py) | Full orchestration: `run` / `run_from_transcript` |

**Hands-on:**

```bash
.venv/bin/lisan analyze --text "وَقُل رَّبِّ زِدْنِي عِلْمًا" -l ar --no-llm
```

### Phase E — Media, ASR, LLM providers

| Step | File | Why |
|------|------|-----|
| E1 | `providers/media/local.py`, `url.py`, `ffmpeg.py` | Fetch + extract audio |
| E2 | `providers/transcription/faster_whisper.py` | Default ASR |
| E3 | `providers/llm/ollama.py`, `openai_compat.py`, `llamacpp.py`, `null.py` | LLM backends |
| E4 | `providers/translation/llm_translator.py` | Translation provider wrapping LLM |

### Phase F — Persist, render, CLI

| Step | File | Why |
|------|------|-----|
| F1 | [`src/lisan/store/jobs.py`](../src/lisan/store/jobs.py) | Job rows + `document.json` on disk |
| F2 | [`src/lisan/render/registry.py`](../src/lisan/render/registry.py) | Format registry |
| F3 | `render/markdown.py`, `exporters.py`, `subtitles.py` | Concrete exporters |
| F4 | [`src/lisan/cli/main.py`](../src/lisan/cli/main.py) | All CLI commands |

### Phase G — API

| Step | File | Why |
|------|------|-----|
| G1 | [`src/lisan/api/worker.py`](../src/lisan/api/worker.py) | Thread-pool job runner |
| G2 | [`src/lisan/api/app.py`](../src/lisan/api/app.py) | Routes, SSE, CORS, static UI mount |

**Hands-on:**

```bash
.venv/bin/pytest tests/integration/test_api.py -q
```

### Phase H — Frontend

| Step | File | Why |
|------|------|-----|
| H1 | [`apps/web/README.md`](../apps/web/README.md) | How to run the UI |
| H2 | [`apps/web/next.config.ts`](../apps/web/next.config.ts) | Static export + trailing slash |
| H3 | [`apps/web/src/lib/types.ts`](../apps/web/src/lib/types.ts) | TS mirrors of Python domain |
| H4 | [`apps/web/src/lib/api.ts`](../apps/web/src/lib/api.ts) | REST + EventSource |
| H5 | `components/Provenance.tsx` | Trust marks |
| H6 | `components/SubmitForm.tsx` | Create job |
| H7 | `components/JobProgress.tsx` | Stage checklist |
| H8 | `app/jobs/[[...id]]/JobClient.tsx` | SSE → document |
| H9 | `components/DocumentView.tsx` | Final learner view |
| H10 | `app/page.tsx`, `library/page.tsx`, `layout.tsx`, `globals.css` | Shell |

**Hands-on:**

```bash
# Terminal 1
.venv/bin/lisan serve

# Terminal 2
cd apps/web && npm run dev
# open http://localhost:3000
```

### Phase I — Tests & packaging

| Step | File | Why |
|------|------|-----|
| I1 | [`tests/conftest.py`](../tests/conftest.py) | Hermetic fixtures (`null` LLM, tmp data dir) |
| I2 | `tests/unit/*`, `tests/integration/*` | What each suite protects |
| I3 | [`pyproject.toml`](../pyproject.toml) | Extras, markers, entrypoints |

---

## 7. Deep dive: backend modules

### 7.1 Domain (`src/lisan/domain/`)

**`provenance.py`**

- `Source` — where a claim came from
- `Certainty` — how sure we are; `.needs_flag` drives UI
- Factories: `Evidence.deterministic(...)`, `.generated(...)`, `.from_source(...)`
- `Evidence.prefer(a, b)` — keep the stronger provenance

**`models.py`**

- `Token` — surface form + optional attributed analytics + optional `TimeSpan`
- `Translation` — literal / natural / context
- `Line` — study unit; `token_at(t)` for timed lookup
- `PassageInsight` — summary, themes, vocabulary, cultural notes
- `ProcessingStep` — audit trail (`ok | skipped | degraded | failed`)
- `LearningDocument` — top-level; `schema_version` is the migration signal

### 7.2 Pipeline (`src/lisan/pipeline/`)

**`Pipeline.run(origin, workdir)`** — media path  
**`Pipeline.run_from_transcript(text, language, title)`** — text path

Essential path (abort on failure): fetch → extract audio → transcribe  
Analysis path (degrade): morph → LLM glosses → insight / vocabulary

`_merge_llm_words` only fills **empty** deterministic fields. Contextual meaning
is always model-owned.

### 7.3 Providers (`src/lisan/providers/`)

Kinds: `media | audio | transcription | morphology | transliteration | translation | llm`

| Kind | Built-in names |
|------|----------------|
| media | `local-file`, `url` (yt-dlp) |
| audio | `ffmpeg` |
| transcription | `faster-whisper`, `null` |
| morphology | `builtin`, `camel-tools` |
| transliteration | `builtin`, `buckwalter` |
| llm | `ollama`, `openai-compatible`, `llamacpp`, `null` |
| translation | `llm`, `null` |

Third-party plugins: Python entry-point group `lisan.providers` (see
`pyproject.toml`).

### 7.4 Languages (`src/lisan/languages/`)

`@register_language` processors. Unknown language → generic processor; the job
does not die. Arabic is the deepest implementation (clitics, tashkeel, RTL).

### 7.5 Store (`src/lisan/store/jobs.py`)

- SQLite (WAL) for job metadata
- `jobs/{id}/document.json` for the full document
- Statuses: `pending | running | complete | failed | cancelled`
- `to_dict()` is the wire format for REST + SSE

### 7.6 API (`src/lisan/api/`)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | Liveness |
| GET | `/api/system` | Formats, languages, provider health, config snippet |
| POST | `/api/jobs` | URL or text → 202 |
| POST | `/api/jobs/upload` | Multipart file |
| GET | `/api/jobs` | List |
| GET | `/api/jobs/{id}` | Status (`JobResponse`) |
| GET | `/api/jobs/{id}/events` | SSE `progress` then `done` |
| GET | `/api/jobs/{id}/document` | Full JSON document |
| GET | `/api/jobs/{id}/export?fmt=` | markdown/json/html/srt/vtt/anki |
| DELETE | `/api/jobs/{id}` | Delete job + files |

Static UI: if `apps/web/out/index.html` exists (or `LISAN_WEB_DIR`), FastAPI
serves it and SPA-falls back `/jobs/<id>/` to the jobs shell.

### 7.7 CLI commands

| Command | Purpose |
|---------|---------|
| `lisan process <source>` | URL/file → document |
| `lisan analyze` | Text only (`--text` / `--file`) |
| `lisan doctor` | Dependency / provider health |
| `lisan providers` | Registry snapshot |
| `lisan languages` | Registered processors |
| `lisan config` | Dump resolved settings |
| `lisan models download` / `models list` | Prefetch Whisper |
| `lisan serve` | API (+ UI if built) |
| `lisan version` | Version |

Useful flags: `--no-llm`, `-f markdown|json|…`, `-o path`, `-l ar`.

### 7.8 Render formats

`markdown`, `json`, `html`, `srt`, `vtt`, `anki` — see `render/registry.py`.

---

## 8. Deep dive: frontend

### Mental model

```text
SubmitForm → POST /api/jobs → full navigate /jobs/<id>/
JobClient  → getJob + EventSource(progress|done) → getDocument
DocumentView → lines + provenance + export links
Library    → listJobs / deleteJob
```

### Why almost everything is `"use client"`

The backend is on the user's machine. Fetching during Next SSR would make the
Next server the API client, break static export, and fight the local-first
model. The browser talks to `LISAN_API` directly.

### Why `/jobs/[[...id]]` + `window.location.assign`

Static export only pre-renders `/jobs/`. Unknown ids are served the same HTML
shell by FastAPI. Client reads the id from the pathname. Submit uses full
navigation so unknown paths resolve without Next client-router 404s.

### Env

| Variable | Meaning |
|----------|---------|
| `NEXT_PUBLIC_LISAN_API` | API base (default `http://127.0.0.1:8000`); baked in at **build** time for export |
| `LISAN_WEB_DIR` | Override path to `out/` for the API process |

---

## 9. Data flow walkthroughs

### 9.1 Text analysis (happy path)

1. User submits Arabic text (CLI or UI).
2. Job created (`source_kind=text`).
3. Worker calls `Pipeline.run_from_transcript`.
4. Detect language → normalize → segment → tokenize.
5. Builtin morphology + transliteration (deterministic).
6. LLM fills gaps + three translation layers (or skips with warning if null/down).
7. Document saved; SSE emits `done`; UI loads JSON and renders.

### 9.2 URL / file media path

1. MediaSource downloads or copies file into job workspace.
2. ffmpeg extracts 16 kHz mono WAV.
3. faster-whisper produces timed transcript.
4. Same analysis path as §9.1 from language detection onward.
5. Subtitle exports (`srt`/`vtt`) need timings from ASR.

### 9.3 LLM unavailable

`--no-llm` or `llm.provider=null` or Ollama 500:

- Transcription / morphology / translit still run
- Document `warnings[]` explain skipped stages
- UI shows amber “Some steps did not complete”

---

## 10. Configuration reference

Loaded from: defaults → `.env` → environment.

Nested fields use `__`, e.g. `LISAN_LLM__PROVIDER=ollama`.

| Area | Important knobs |
|------|-----------------|
| `transcription` | `provider`, `model`, `device`, `compute_type`, `word_timestamps` |
| `llm` | `provider`, `model`, `base_url`, `temperature`, `concurrency` |
| `linguistics` | `morphology_provider`, `transliteration_scheme` |
| `pipeline` | `language`, `continue_on_stage_error`, line length limits |
| `storage` | `data_dir`, `database_url`, `max_upload_mb` |
| `media` | `sample_rate` (16000), `max_duration` |
| `api` | `host`, `port`, `cors_origins`, `max_concurrent_jobs` |
| top-level | `offline`, `device`, `log_level` |

Inspect live config:

```bash
lisan config
```

---

## 11. How to install and run

### 11.1 Backend

```bash
cd /path/to/lisan
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[all,dev]'   # or '.[api,asr,dev]' as needed

# System dependency for audio
# sudo apt install ffmpeg   # or brew install ffmpeg

lisan doctor
lisan version
```

### 11.2 Optional LLM

```bash
# example: Ollama
ollama pull <your-model>
# then in settings / env:
export LISAN_LLM__PROVIDER=ollama
export LISAN_LLM__MODEL=<your-model>
```

### 11.3 CLI quick start

```bash
lisan analyze --text "وَقُل رَّبِّ زِدْنِي عِلْمًا" -l ar
lisan analyze --text "…" -l ar --no-llm -f json -o /tmp/out.json
lisan process /path/to/audio.mp3 -l ar
```

### 11.4 API + UI

**Dev (two processes):**

```bash
lisan serve                          # :8000
cd apps/web && npm install && npm run dev   # :3000
```

**Production (one process):**

```bash
cd apps/web && npm run build         # writes out/
lisan serve                          # serves API + out/ on :8000
```

---

## 12. How to test everything

### 12.1 Philosophy

Default suite is **hermetic**:

- Temp `data_dir` / SQLite
- `llm.provider = "null"`
- No network
- Asserts the **deterministic** half of output (must never regress)

Real LLM / Whisper downloads opt in via markers.

### 12.2 Markers (`pyproject.toml`)

| Marker | Meaning |
|--------|---------|
| `slow` | Model download or real inference |
| `integration` | Multiple components |
| `requires_ffmpeg` | Needs ffmpeg binary |
| `requires_llm` | Needs a running LLM server |

### 12.3 Commands

```bash
# One-shot local smoke (doctor + pytest + example analyze)
./scripts/smoke.sh

# Full default suite (should be green offline)
.venv/bin/pytest tests/ -q

# Unit only
.venv/bin/pytest tests/unit -q

# API + CLI integration
.venv/bin/pytest tests/integration -q

# Skip anything heavy
.venv/bin/pytest -m "not slow and not requires_llm" -q

# One file
.venv/bin/pytest tests/unit/test_arabic.py -q

# Lint / types (Python)
.venv/bin/ruff check src/ tests/
# mypy if you use it: .venv/bin/mypy src/lisan

# Frontend
cd apps/web
npx tsc --noEmit
npx eslint .
npm run build
# or: ./scripts/build-web.sh

# Docker (builds web UI inside the image)
docker compose -f docker/docker-compose.yml up --build
```

CI runs the same Python + web checks on every push/PR (`.github/workflows/ci.yml`).

### 12.4 Manual smoke checklist

| Check | How |
|-------|-----|
| Health | `curl -s localhost:8000/api/health` |
| System | `curl -s localhost:8000/api/system \| jq .providers` |
| Text job | UI Text tab or `POST /api/jobs` with `{"text":"…","language":"ar"}` |
| SSE | Open job page; percent and stage list advance |
| Document | Word table, Arabic RTL, provenance legend |
| Export | Click MARKDOWN / `GET …/export?fmt=markdown` |
| Library | List + Delete |
| Static UI | `npm run build` then `lisan serve` → open `:8000/` |
| Offline | `LISAN_OFFLINE=true`; URL mode disabled / blocked |

### 12.5 Acceptance examples (from the original brief)

```text
وَقُل رَّبِّ زِدْنِي عِلْمًا
ذَهَبَ الطَّالِبُ إِلَى الْمَدْرَسَةِ
```

Same text lives in:

- `tests/fixtures/ayah.txt` / `student_sentence.txt` (loaded by `tests/conftest.py` as `AYAH` / `SENTENCE`)
- `examples/text/` (for manual CLI / UI practice — see `examples/README.md`)

---

## 13. How to add a feature safely

1. **Domain first** — if the document shape changes, update `models.py` /
   `provenance.py`, bump or document `schema_version`, then mirror
   `apps/web/src/lib/types.ts`.
2. **Prefer a provider** — new external capability = new `@register` implementation
   behind an existing protocol when possible.
3. **Degrade, don't invent** — optional stages go through `_run_stage` style
   handling; never fake morphology or glosses.
4. **Provenance** — every new analytical field is `Attributed[...]`.
5. **Tests** — unit test deterministic logic; integration test API contract;
   keep default suite offline.
6. **UI** — mark model/uncertain output only; keep translation layers separate.

---

## 14. Licensing notes

- Project license: **Apache-2.0** (`LICENSE`).
- **camel-tools** Python code is MIT, but CALIMA **databases are GPL v2**.
  Installing `lisan[camel]` pulls GPL data into your environment. The
  **builtin** morphology is the permissive default.
- **NLLB-200** is CC-BY-NC and is intentionally **not** a default dependency.
- You are responsible for complying with source platform terms and copyright
  when downloading media.

---

## 15. Glossary

| Term | Meaning |
|------|---------|
| **ASR** | Automatic speech recognition (Whisper) |
| **Attributed** | Value + Evidence pair |
| **Clitic** | Attached particle (e.g. وَـ, ـني) segmented for analysis |
| **DIN 31635** | Default Arabic romanization scheme |
| **Job** | One analysis run tracked in SQLite |
| **LearningDocument** | Final structured learning artifact |
| **Morphology** | Lemma, root, POS, features |
| **Null provider** | Stub that returns empty / unavailable without crashing |
| **Provenance** | Where a claim came from and how certain it is |
| **Remedy** | Human instruction on a `LisanError` |
| **SSE** | Server-Sent Events (one-way progress stream) |
| **Tashkeel** | Arabic diacritics |
| **Token** | One analyzed word in a line |

---

## 16. Self-check: do you understand it?

You are done when you can answer all of these without looking up:

1. What is the difference between `literal`, `natural`, and `context` translation?
2. Why does the UI put `~` on some fields but not others?
3. Which pipeline stages are fatal vs degradable?
4. How does a text job differ from a URL job in stages and in `JobProgress`?
5. How does `registry.create("llm", settings.llm.provider)` get that class?
6. Where does a finished document live on disk?
7. What does `GET /api/jobs/{id}/events` emit, and when does it stop?
8. Why is the Next app statically exported and served by FastAPI?
9. Why do default tests set `llm.provider = "null"`?
10. How would you add a new export format end-to-end?

If any answer is fuzzy, go back to the matching **Phase** in §6 and re-read that
file with the hands-on command.

---

## Quick “start here today” path (2–3 hours)

1. Read §1–§4 of this guide.
2. Run Phase A–D reading order + `pytest tests/unit/test_arabic.py` +
   `lisan analyze … --no-llm`.
3. Run `pytest tests/integration/test_api.py` and skim `api/app.py`.
4. Start `lisan serve` + `npm run dev`; submit the ayah as text; watch SSE →
   document.
5. Re-read `pipeline.py` and `DocumentView.tsx` with a real JSON document open.

That path covers ~90% of day-to-day contribution. The rest of this guide is the
reference for the remaining 10%.
