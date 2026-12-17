@echo off
REM VeriLoop authorship header
REM Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
REM AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
REM Human contribution: we deployed the system with Docker on Windows and reported the port and configuration problems fixed here.
REM VeriLoop on Windows: start.bat (full system) or start.bat demo (offline demo)
if "%1"=="demo" (
  docker compose --profile demo up --build demo
) else (
  if not exist .env copy .env.example .env
  docker compose up --build -d
  echo Open http://localhost:8000
)
