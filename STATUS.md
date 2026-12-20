# STATUS

Last updated: 2026-12-20. Update this file whenever progress or plans change.

## Done

- **Model research and registry.** 32 records with verified year coverage and licenses in `registry/models.json`. Only openly licensed models.
- **MVP lineup approved:** MonadGPT (1600–1700), TimeCapsuleLLM v2 (1800–1875), GPT-1900 (1876–1900), talkie 1930 (1900–1931), TiMaGPT2 (2011–2022). The 1932–2010 gap is hatched on the timeline. GPT-1964 rejected.
- **Main page (MVP).** Frosted glass over a deep blue gradient; each model's answer card styled after its era (parchment, Victorian newspaper, 1899 letter card, 1930s typed wire, 2010s browser). Calls the gateway, falls back to built-in samples.
- **Gateway.** FastAPI on port 8787: one SSE stream for up to 4 eras, per-model adapters, cache, 15 questions/day per IP.
- **talkie 1930 runs live** through Ollama on Kyrylo's RTX 4060.
- **Public GitHub repo** with English README and screenshots (for the CV).
- **Fine-tuning dataset** for TimeCapsuleLLM: 959 train + 50 eval Q&A pairs. Answers are real, unedited passages from `postgrammar/london-llm-1800`; about a third of candidates dropped as post-1875.
- **LoRA training script** (`finetune/train_lora_modal.py`), CPU smoke test passed.

## Active workstreams

| Workstream | State | Blocked on |
|---|---|---|
| LoRA fine-tuning of TimeCapsuleLLM v2 | Dataset and script ready; Modal client installed and logged in on Kyrylo's PC | Modal refuses L4 GPU without a payment method. Next: try T4 on Modal (switch bf16 to fp16), else run locally on the RTX 4060 with torch and the model on E: (close Ollama first) |
| Dataset size | 959 pairs made; Kyrylo asked for 3000 | His choice: keep ~1000 hand-curated, or generate more with an LLM on Modal (needs a card) |
| Test questions | 16 drafts in `registry/test-questions.json` | Kyrylo to pick 10–15 |
| Other models live | Only talkie is live; the rest give sample answers | Cloud hosting (Modal adapter not written; needs a card) |

## Plan

1. Run the LoRA training (T4 on Modal or local GPU), compare before/after answers on the test questions, add the numbers to README.
2. Plug the fine-tuned TimeCapsuleLLM into the gateway (Ollama or local adapter).
3. Write the Modal adapter in the gateway and host MonadGPT, GPT-1900, TiMaGPT2 once Modal has a card with a spend limit.
4. Finalize the test question set and pre-generate cached answers for them.
5. Deploy the site publicly (static site + gateway).
6. Phase 2, optional: 1950s stylization LoRA on a modern 3–8B model to cover part of the gap, labeled as stylization.

## Open decisions for Kyrylo

- Dataset size: ~1000 curated vs 3000 generated.
- Attach a virtual card with a small limit to Modal (unblocks GPU runs and cloud hosting).
- Pick the final test questions.
