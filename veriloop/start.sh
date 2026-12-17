#!/usr/bin/env bash
# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we deployed the system with Docker on Windows and reported the port and configuration problems fixed here.
# VeriLoop on macOS / Linux: ./start.sh (full system) or ./start.sh demo (offline demo)
set -e
cd "$(dirname "$0")"
if [ "${1:-}" = "demo" ]; then exec docker compose --profile demo up --build demo; fi
[ -f .env ] || { cp .env.example .env; echo "Created .env: add your ANTHROPIC_API_KEY, then run ./start.sh again"; exit 0; }
docker compose up --build -d && echo "Open http://localhost:8000"
