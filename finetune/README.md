# Fine-tuning TimeCapsuleLLM v2 (1800–1875) into Q&A

Status (2026-12-20): dataset ready, training script ready and smoke-tested on CPU. The GPU run has not happened yet.

TimeCapsuleLLM v2 is a base model trained from scratch on London texts from 1800–1875. It continues text instead of answering questions. The goal here is a small LoRA adapter that teaches it to answer, **without teaching it anything written after 1875**.

## Files
- `build_pairs.py`: picks passages from the corpus, filters out later texts, builds the pairs.
- `train.jsonl`: 959 training pairs. The `text` field is `Question: ...\nAnswer: ...`, the same wrapper the site uses at inference.
- `eval.jsonl`: 50 held-out pairs for the before/after comparison.
- `train_lora_modal.py`: LoRA training on a Modal L4 GPU with a hard timeout. It answers the test questions before and after training and saves both side by side.

## How the dataset was built
1. **Corpus:** [`postgrammar/london-llm-1800`](https://huggingface.co/datasets/postgrammar/london-llm-1800) on Hugging Face (ODC-BY). One of 239 shards (~0.5 GB) was used. The texts are stored pre-tokenized, so they are decoded with the corpus tokenizer.
2. **Instruction back-translation** ([Li et al., 2023](https://arxiv.org/abs/2308.06259)): every answer is a real, unedited period passage of 60–150 words. Only the question is written afterwards. Questions carry no facts, so no modern knowledge leaks into what the model learns to say.
3. **Filters:** OCR noise, passages that start mid-thought (with a pronoun), anachronistic words, American spelling, and markers of 1880s–1920s North American farm journals.

About a third of the candidate passages turned out to be later than 1875 (the corpus has no per-text dates and includes, for example, *The Farmer's Advocate* from Ontario), which is why the filters matter. This also suggests the base model itself may have small post-1875 leaks.

## Known limits
- The filters catch most later texts, but not all.
- Questions were written from the opening of each passage, so small mismatches may remain.
- Most passages are about farming, horses and medicine, because that is what the corpus contains.

## Run
```bash
pip install modal
modal setup                       # one-time browser login; the token lives in ~/.modal.toml, not here
modal run train_lora_modal.py     # baseline answers -> LoRA -> answers again
```
Expected cost: about $0.2–0.4 on one L4. Results are written to `results-<timestamp>.md` (git-ignored). The adapter stays in the Modal Volume `timecapsule-lora`.

## Data license
The answer texts come from `postgrammar/london-llm-1800`, released under the [Open Data Commons Attribution License (ODC-BY)](https://opendatacommons.org/licenses/by/1-0/). The original texts are public-domain 19th-century publications.
