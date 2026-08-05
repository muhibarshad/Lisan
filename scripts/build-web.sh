#!/usr/bin/env bash
# Build the Next.js static export into apps/web/out for lisan serve / Docker.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/apps/web"

if [[ ! -d node_modules ]]; then
  npm ci
fi

npm run build

echo "==> static export ready at apps/web/out"
echo "    restart: lisan serve"
