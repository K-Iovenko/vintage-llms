# Vintage LLMs gateway

Takes one question and a list of years, sends it to the right model for each year,
streams all answers back. Contract: API.md.

## Run on Windows (PowerShell, in the gateway folder)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8787

First run only for the first three lines. Next time: Activate.ps1 + uvicorn.
If Activate.ps1 is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Open http://localhost:8787/docs to try it in the browser.

## Backends
backends.json says who answers for each model:
- `mock`: canned answer from mock_answers.json, streamed word by word. Instant, free.
- `ollama`: a real model in local Ollama (talkie is set up this way).

`FORCE_MOCK=1` makes every model answer from mock (fast UI work):
`$env:FORCE_MOCK="1"; uvicorn app:app --port 8787`

The registry is read from ..\registry\models.json (or set REGISTRY_PATH).
Cache and limits live in memory and reset on restart.
