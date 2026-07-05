#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment…"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Installing dependencies…"
pip install -q --upgrade pip
pip install -q -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example."
fi

echo
echo "Checklist before this works end to end:"
echo "  1) Qdrant is running:  docker compose up -d"
echo "  2) LM Studio server is started, with BOTH models loaded:"
echo "       - text-embedding-nomic-embed-text-v1.5"
echo "       - qwen2.5-0.5b-instruct"
echo "  3) (Optional) ingest the Constitution/BNS PDF — see the README."
echo
echo "Starting Habeas on http://localhost:8000 …"
cd backend
exec uvicorn main:app --host 0.0.0.0 --port 8000 --reload
