# Vintage LLMs: a time machine for language models

Ask one question and compare how language models from different eras answer it. Each model was trained only on texts written before a certain year, so a 17th-century model, a Victorian one and a 1930s one each answer with the knowledge, language and prejudices of their own time. An interactive timeline covers 1600–2024.

> Personal project, in progress. The MVP runs locally; phase 2 (LoRA fine-tuning) is under way.

![Main page: timeline of models from 1600 to 2024](docs/timeline.jpg)

![One question, answers in era-styled cards](docs/answers.jpg)

*Screenshots of the main page with the gateway in sample mode (`FORCE_MOCK=1`); the answers shown are canned samples. talkie 1930 also runs live through Ollama.*

## Models

Only openly licensed models are used. Weights are not stored here: they are pulled from Hugging Face.

| Era on the timeline | Model | Type | Size | License |
|---|---|---|---|---|
| 1600–1700 | [MonadGPT](https://huggingface.co/Pclanglais/MonadGPT) | Stylization: Mistral 7B fine-tuned on 17th-century texts | 7B | Apache-2.0 |
| 1800–1875 | [TimeCapsuleLLM v2](https://huggingface.co/haykgrigorian/TimeCapsuleLLM-London-1800-1875-v2-1.2B) | Trained from scratch on London texts | 1.2B | MIT |
| 1876–1900 | [GPT-1900](https://huggingface.co/mhla/gpt1900-instruct-v3-sft) | Trained from scratch on pre-1900 text, chat version | 3.3B | MIT |
| 1900–1931 | [talkie 1930](https://huggingface.co/talkie-lm/talkie-1930-13b-it) | Trained from scratch on pre-1931 text, dialogue-tuned | 13B | Apache-2.0 |
| 2011–2022 | [TiMaGPT2](https://huggingface.co/Ti-Ma/TiMaGPT2-2022) | Trained from scratch, one checkpoint per year | 117M | CC0-1.0 |

**1932–2010 is an honest gap:** no open, licensed model covers it yet, so it is hatched on the timeline instead of being faked with a modern model. The full catalogue, including models that were checked and rejected (no license, unreleased weights), is in [`registry/models.json`](registry/models.json).

## What works and what is in progress

| Part | Status |
|---|---|
| Model research and registry with verified year coverage and licenses | Done |
| Main page: timeline, question box, era-styled answer cards | Done (MVP) |
| FastAPI gateway: one streaming API, per-model adapters, cache, daily limit | Done |
| talkie 1930 answering live via Ollama on a local RTX 4060 | Working |
| Other models | Sample answers for now; cloud hosting on Modal planned |
| LoRA fine-tuning of TimeCapsuleLLM into Q&A ([`finetune/`](finetune/)) | In progress: dataset and training script ready, GPU run next |

## Architecture

```
site/index.html  ──POST /ask (SSE)──►  gateway/app.py (FastAPI, :8787)
                                          │  year → model (registry/models.json)
                                          ├─ ollama adapter → local Ollama (talkie 1930)
                                          ├─ mock adapter   → mock_answers.json
                                          └─ (planned) Modal endpoints
```

- One request asks up to 4 eras; all answers stream back in one Server-Sent Events stream. A failure in one model does not stop the others.
- Base models (which continue text rather than answer) get the question wrapped in a period-appropriate opening, configured per model in [`gateway/backends.json`](gateway/backends.json).
- API contract: [`gateway/API.md`](gateway/API.md).

## Run locally

Needs Python 3.10+. Optional: [Ollama](https://ollama.com) for a real model.

```bash
# 1. Gateway
cd gateway
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
FORCE_MOCK=1 uvicorn app:app --port 8787    # sample answers, no GPU
# Windows PowerShell: $env:FORCE_MOCK="1"; uvicorn app:app --port 8787

# 2. Site (second terminal)
cd site
python -m http.server 8000
# open http://localhost:8000
```

For a live 1930 model, install Ollama, run `ollama pull postpostmodern/talkie-1930`, and start the gateway without `FORCE_MOCK`. Interactive API docs: http://localhost:8787/docs.

## Repository layout

```
site/        main page (HTML/CSS/JS, no build step) and a standalone talkie chat
gateway/     FastAPI gateway, adapters config, API contract, sample answers
registry/    model catalogue (models.json) and test questions
finetune/    phase 2: dataset builder, train/eval pairs, Modal LoRA script
docs/        screenshots
```

## Dataset

The fine-tuning pairs in [`finetune/`](finetune/) use real, unedited passages from the open corpus [`postgrammar/london-llm-1800`](https://huggingface.co/datasets/postgrammar/london-llm-1800) (ODC-BY) as answers; only the questions were written afterwards. About a third of candidate passages were filtered out as anachronistic. Details and limits: [`finetune/README.md`](finetune/README.md).

## Stack

Python, FastAPI, Server-Sent Events, Ollama, Hugging Face Transformers + PEFT (LoRA), Modal, HTML/CSS/JS.

## Disclaimer

These models speak with the views of their time, including outdated medicine, prejudice and plain mistakes. Nothing they say is advice for today.

## License

Code: MIT, see [LICENSE](LICENSE). Each model keeps its own license; the training texts are under ODC-BY.
