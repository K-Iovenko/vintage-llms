# Gateway API (v0.1)

Base URL (local): `http://localhost:8787`. CORS: any origin (`*`), including `null` for file://.

## GET /health
`200 {"ok": true, "models": ["monadgpt-7b", ...], "force_mock": false}`

## GET /models
Selected models sorted by year: `id, display_name, era_label, timeline_span, cutoff_year, type, size, license, source_url, base, adapter`.

## POST /ask
Body: `{"question": str (1–300 chars), "years": [int] (1–4 items)}`.
Each year resolves to the model whose `timeline_span` covers it (first match by cutoff):
MonadGPT 1600–1700, TimeCapsuleLLM 1800–1875, GPT-1900 1876–1900, talkie 1900–1931,
TiMaGPT2 one checkpoint per year 2011–2022. Gaps: 1701–1799, 1932–2010, after 2022.

Response: `text/event-stream`, one stream for all years. Header `X-Questions-Left`.
- `event: start` `{"year", "model_id", "display_name", "base", "adapter"}`
- `event: token` `{"year", "text"}`
- `event: done` `{"year", "finish_reason": "stop"|"length", "cached", "elapsed_ms"}`
- `event: error` `{"year", "message"}` (that year only; others keep streaming; a gap year gets this at once)
- `event: end` `{}` (whole request finished)

Errors: `422` if no year resolves or the body is invalid; `429` when the daily limit
(`QUESTIONS_PER_DAY`, default 15 per IP) is used up. A question whose answers are all cached
doesn't count toward the limit.
