# CLAUDE.md: project map

Read this first, then [STATUS.md](STATUS.md). Open only the files listed for your task; do not re-read the whole project.

## What this is

Vintage LLMs: a site where one question goes to several "vintage" language models (each trained only on texts before a certain year) and their answers are shown side by side on a 1600–2024 timeline. MVP runs locally; phase 2 is LoRA fine-tuning. Owner: Kyrylo (talks in Ukrainian; the site, code, commits and README are in English). Public repo, part of his CV.

## Where things live

There are three places. The repo is the clean, public copy.

| Place | What is there |
|---|---|
| This repo (`K-Iovenko/vintage-llms`) | Public code: `site/`, `gateway/`, `registry/`, `finetune/`, `docs/` screenshots |
| `/mnt/project-files/` (shared project folder, cloud threads only) | Working copies and drafts: everything in the repo plus the brief, skill files, design versions, large candidate datasets, charts |
| Kyrylo's PC, `C:\vintage-llms-vibecode\` (Windows, RTX 4060 8 GB, 16 GB RAM) | Where things actually run: `gateway\`, `site\`, `registry\`, `finetune-timecapsule\`, Ollama with talkie 1930 |

### Repo layout

```
site/index.html          main page: timeline, question box, era-styled answer cards (no build step)
site/talkie-chat.html    standalone chat with local talkie via Ollama
gateway/app.py           FastAPI gateway, port 8787: POST /ask -> SSE, per-model adapters, cache, daily limit
gateway/backends.json    adapter per model (mock | ollama), style chat | completion
gateway/API.md           API contract between site and gateway
registry/models.json     model catalogue: years, license, weights, hf_repo, selected=true for MVP lineup
registry/test-questions.json  16 draft test questions (3 need a "views of their time" notice)
finetune/                phase 2: build_pairs.py, train.jsonl (959), eval.jsonl (50), train_lora_modal.py, README
```

### Only in `/mnt/project-files/`

```
vintage-llm-hub-summary.md     full product brief
skill-frontend-design.md       rules for any UI/CSS/layout work
skill-data-viz.md.md           rules for any chart/timeline/dashboard work
fine-tuning-plan.md            phase 2 plan (Modal, costs)
mvp-main-page/                 design versions (index-v1-uk, index-v2-static, index = current)
finetune-timecapsule/          candidates*.jsonl (large, not in repo), pilot review, question batches
charts/                        epoch coverage chart (old, Ukrainian)
```

## Find the right file for a task

| Task | Open |
|---|---|
| UI, CSS, page layout | `site/index.html` + `/mnt/project-files/skill-frontend-design.md` |
| Timeline, charts | `/mnt/project-files/skill-data-viz.md.md` first, then frontend skill |
| Gateway, API, new model adapter | `gateway/API.md`, `gateway/app.py`, `gateway/backends.json` |
| Which models, years, licenses | `registry/models.json` |
| Fine-tuning | `finetune/README.md`, `finetune/train_lora_modal.py` |
| Product scope questions | `/mnt/project-files/vintage-llm-hub-summary.md` |

## How to run

```bash
cd gateway && pip install -r requirements.txt
FORCE_MOCK=1 uvicorn app:app --port 8787     # sample answers, no GPU
cd site && python -m http.server 8000        # open http://localhost:8000
```

Live talkie: Ollama with `postpostmodern/talkie-1930`, gateway without `FORCE_MOCK`. The page must be served over http (Ollama CORS blocks `file://`). talkie needs an "It is the year 1930" system prompt.

## Rules

- Site UI and model answers are in English. Replies to Kyrylo are in Ukrainian.
- UI work follows `skill-frontend-design.md` (no default-looking styles). Charts follow `skill-data-viz.md.md`. Combined tasks: data-viz first, then frontend.
- Only openly licensed models. The 1932–2010 gap stays honest (hatched), never filled with a modern model.
- Never commit weights, `.env`, keys or Modal tokens (`.modal.toml`). Large candidate files stay out of git.
- Kyrylo's C: drive is nearly full: big models and caches go to E: (`OLLAMA_MODELS`, `HF_HOME`).
- Ask before any paid cloud run. Modal has no card attached yet.
- When work changes progress or plans, update [STATUS.md](STATUS.md) in the same commit.
- Keep the repo and `/mnt/project-files/` in sync when you change shared code.
