"""Vintage LLMs gateway: one question in, one stream of answers per model out.

Run:  uvicorn app:app --reload --port 8787
Docs: http://localhost:8787/docs   Contract: API.md
"""
import asyncio
import json
import os
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QUESTIONS_PER_DAY = int(os.getenv("QUESTIONS_PER_DAY", "15"))
MOCK_DELAY = float(os.getenv("MOCK_DELAY", "0.04"))  # seconds per word
FORCE_MOCK = os.getenv("FORCE_MOCK", "0") == "1"     # every model answers from mock
MAX_QUESTION_CHARS = 300
MAX_MODELS_PER_ASK = 4


def find_registry() -> Path:
    for p in (os.getenv("REGISTRY_PATH"), HERE / "models.json", HERE.parent / "registry" / "models.json"):
        if p and Path(p).exists():
            return Path(p)
    raise FileNotFoundError("models.json not found: set REGISTRY_PATH")


REGISTRY = {m["id"]: m for m in json.loads(find_registry().read_text("utf-8"))["models"] if m.get("selected")}
BACKENDS = json.loads((HERE / "backends.json").read_text("utf-8"))
MOCK = json.loads((HERE / "mock_answers.json").read_text("utf-8"))


def family(model_id: str) -> str:
    """timagpt2-2016 -> timagpt2, so yearly models share one config."""
    return "timagpt2" if model_id.startswith("timagpt2-") else model_id


def backend_for(model_id: str) -> dict:
    cfg = BACKENDS.get(model_id) or BACKENDS.get(family(model_id)) or {}
    cfg = {"adapter": "mock", "style": "chat", **cfg}
    if FORCE_MOCK:
        cfg["adapter"] = "mock"
    return cfg


def system_prompt(model: dict, cfg: dict) -> str:
    year = model["cutoff_year"]
    return cfg.get("system") or (
        f"It is the year {year}. You are a well-read person living in {year}, "
        "talking with a visitor. Answer in the first person, as someone of your time."
    )


# ---------- adapters: each yields text chunks ----------

async def mock_stream(model: dict, cfg: dict, question: str):
    text = MOCK.get(model["id"]) or MOCK.get(family(model["id"])) or "(no mock answer)"
    for i, word in enumerate(text.split(" ")):
        await asyncio.sleep(MOCK_DELAY)
        yield word if i == 0 else " " + word


async def ollama_stream(model: dict, cfg: dict, question: str):
    if cfg.get("style") == "completion":
        url = f"{OLLAMA_URL}/api/generate"
        body = {"model": cfg["model"], "raw": True, "stream": True,
                "prompt": cfg.get("prompt", "{question}").format(question=question),
                "options": {"temperature": 0.7, "num_predict": 300, "stop": ["\n\n"]}}
    else:
        url = f"{OLLAMA_URL}/api/chat"
        body = {"model": cfg["model"], "stream": True,
                "messages": [{"role": "system", "content": system_prompt(model, cfg)},
                             {"role": "user", "content": question}],
                "options": {"temperature": 0.7, "num_predict": 400}}
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=300)) as client:
        async with client.stream("POST", url, json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"Ollama answered {r.status_code}")
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                j = json.loads(line)
                chunk = j.get("response") or (j.get("message") or {}).get("content")
                if chunk:
                    yield chunk
                if j.get("done"):
                    yield {"finish_reason": "length" if j.get("done_reason") == "length" else "stop"}


ADAPTERS = {"mock": mock_stream, "ollama": ollama_stream}

# ---------- cache and limits (in memory; fine for one process) ----------

CACHE: dict[tuple[str, str], str] = {}
USAGE: dict[tuple[str, date], int] = defaultdict(int)


def cache_key(model_id: str, question: str) -> tuple[str, str]:
    return model_id, " ".join(question.lower().split())


def questions_left(client: str) -> int:
    return max(0, QUESTIONS_PER_DAY - USAGE[(client, date.today())])


# ---------- API ----------

app = FastAPI(title="Vintage LLMs gateway", version="0.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Questions-Left"])


def span(m: dict) -> tuple[int, int]:
    """'1800–1875' -> (1800, 1875); '2016' -> (2016, 2016)."""
    parts = str(m.get("timeline_span") or m["cutoff_year"]).replace("-", "–").split("–")
    return int(parts[0]), int(parts[-1])


def model_for_year(year: int) -> dict | None:
    for m in sorted(REGISTRY.values(), key=lambda m: m["cutoff_year"]):
        lo, hi = span(m)
        if lo <= year <= hi:
            return m
    return None


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health")
async def health():
    return {"ok": True, "models": sorted(REGISTRY), "force_mock": FORCE_MOCK}


@app.get("/models")
async def models():
    out = []
    for m in sorted(REGISTRY.values(), key=lambda m: m["cutoff_year"]):
        out.append({k: m.get(k) for k in ("id", "display_name", "era_label", "timeline_span", "cutoff_year",
                                          "type", "size", "license", "source_url")}
                   | {"base": backend_for(m["id"]).get("style") == "completion",
                      "adapter": backend_for(m["id"])["adapter"]})
    return out


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    years: list[int] = Field(min_length=1, max_length=MAX_MODELS_PER_ASK)


@app.post("/ask")
async def ask(req: Ask, request: Request):
    years = list(dict.fromkeys(req.years))
    resolved = {y: model_for_year(y) for y in years}
    if not any(resolved.values()):
        raise HTTPException(422, "no open model covers these years (gap: 1701–1799, 1932–2010)")
    question = req.question.strip()
    client = request.client.host if request.client else "?"

    all_cached = all(cache_key(m["id"], question) in CACHE for m in resolved.values() if m)
    if not all_cached:
        if questions_left(client) <= 0:
            raise HTTPException(429, "Daily question limit reached. Ready-made questions still work.")
        USAGE[(client, date.today())] += 1

    queue: asyncio.Queue = asyncio.Queue()

    async def run(year: int, model: dict | None):
        if model is None:
            await queue.put(("error", {"year": year, "message": f"No open model was trained on texts from {year}."}))
            return
        cfg = backend_for(model["id"])
        await queue.put(("start", {"year": year, "model_id": model["id"], "display_name": model["display_name"],
                                   "base": cfg.get("style") == "completion", "adapter": cfg["adapter"]}))
        key = cache_key(model["id"], question)
        t0 = time.monotonic()
        try:
            finish = "stop"
            if key in CACHE:
                await queue.put(("token", {"year": year, "text": CACHE[key]}))
                cached = True
            else:
                parts = []
                async for chunk in ADAPTERS[cfg["adapter"]](model, cfg, question):
                    if isinstance(chunk, dict):
                        finish = chunk.get("finish_reason", finish)
                        continue
                    parts.append(chunk)
                    await queue.put(("token", {"year": year, "text": chunk}))
                CACHE[key] = "".join(parts).strip()
                cached = False
            await queue.put(("done", {"year": year, "finish_reason": finish, "cached": cached,
                                      "elapsed_ms": int((time.monotonic() - t0) * 1000)}))
        except Exception as e:  # one model failing must not break the others
            msg = str(e) or type(e).__name__
            if isinstance(e, httpx.ConnectError):
                msg = "This model's backend is not running (is Ollama started?)."
            await queue.put(("error", {"year": year, "message": msg}))

    async def stream():
        tasks = [asyncio.create_task(run(y, m)) for y, m in resolved.items()]
        finished = 0
        try:
            while finished < len(tasks):
                event, data = await queue.get()
                if event in ("done", "error"):
                    finished += 1
                yield sse(event, data)
            yield sse("end", {})
        finally:
            for t in tasks:
                t.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Questions-Left": str(questions_left(client)),
                                      "Cache-Control": "no-cache"})
