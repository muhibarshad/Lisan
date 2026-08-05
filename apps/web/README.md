# Lisan web UI

Local-first frontend for the Lisan API. The browser talks only to a backend
running on your machine (`lisan serve`); nothing is uploaded to a third party
unless you configure a remote provider yourself.

## Prerequisites

- Node.js 20+
- A running Lisan API (`pip install 'lisan[api]'` then `lisan serve`)

## Development (two processes)

Terminal 1 — API on port 8000:

```bash
lisan serve
```

Terminal 2 — Next.js on port 3000:

```bash
cd apps/web
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The default API base is
`http://127.0.0.1:8000`. Override with:

```bash
NEXT_PUBLIC_LISAN_API=http://127.0.0.1:8000 npm run dev
```

## Production / single-process

Build a static export, then let the API serve it:

```bash
cd apps/web
npm run build   # writes ./out
lisan serve     # mounts apps/web/out at http://127.0.0.1:8000/
```

Override the export directory with `LISAN_WEB_DIR=/path/to/out` if needed.

Fonts are system stacks (including an Arabic-capable stack) on purpose so an
offline build never needs to reach Google Fonts.

## Scripts

| Command | Purpose |
| --- | --- |
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Static export to `out/` |
| `npm run lint` | ESLint |
