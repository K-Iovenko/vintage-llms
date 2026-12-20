"""Chat LoRA for TimeCapsuleLLM v2 (London 1800-1875) on Modal.

Run from the project folder on your PC (the PC only sends the job; the GPU work
happens in Modal's cloud):

    pip install modal
    modal setup                      # one-time browser login
    modal run train_lora_modal.py    # baseline answers -> LoRA -> answers again

Safety: the GPU function has a hard timeout (TIMEOUT_MIN) and runs on one L4
($0.74/h). Expected cost for ~1000 pairs: about $0.2-0.4.

Output on your PC: results-<timestamp>.json and results-<timestamp>.md with the
test questions answered before and after training. The adapter (~50 MB) is
kept in the Modal Volume "timecapsule-lora", not on your disk.
"""
import json
import pathlib
import time

import modal

BASE = "haykgrigorian/TimeCapsuleLLM-London-1800-1875-v2-1.2B"
GPU = "L4"
TIMEOUT_MIN = 45
EPOCHS = 3
LR = 2e-4
MAX_LEN = 512

HERE = pathlib.Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.57.3", "peft==0.13.2", "accelerate==1.1.1",
                 "safetensors", "sentencepiece", "jinja2")
)
app = modal.App("timecapsule-lora", image=image)
vol = modal.Volume.from_name("timecapsule-lora", create_if_missing=True)


def prompt(q: str) -> str:
    # Same wrapper as in training data and on the site.
    return f"Question: {q}\nAnswer:"


@app.function(gpu=GPU, timeout=TIMEOUT_MIN * 60, volumes={"/out": vol})
def train(train_rows: list, eval_rows: list, test_questions: list) -> dict:
    import math
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16).cuda()
    eos = tok.eos_token_id
    print(f"loaded {BASE} in {time.time()-t0:.0f}s", flush=True)

    @torch.no_grad()
    def answer(m, q):
        ids = tok(prompt(q), return_tensors="pt").input_ids.cuda()
        out = m.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.7, top_p=0.9,
                         repetition_penalty=1.15, eos_token_id=eos, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        import re
        return re.split(r"\n?\s*(?:Question|Answer)\s*:", text)[0].strip()

    torch.manual_seed(0)
    model.eval()
    before = {q: answer(model, q) for q in test_questions}
    print("baseline done", flush=True)

    # Loss only on the answer part: the model learns to answer, not to ask.
    def encode(r):
        p = tok(prompt(r["question"]), add_special_tokens=True).input_ids
        a = tok(" " + r["answer"], add_special_tokens=False).input_ids + [eos]
        ids = (p + a)[:MAX_LEN]
        labels = ([-100] * len(p) + a)[:MAX_LEN]
        return ids, labels

    data = [encode(r) for r in train_rows]
    dev = [encode(r) for r in eval_rows]

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    def batches(rows, bs):
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            n = max(len(x[0]) for x in chunk)
            ids = torch.full((len(chunk), n), tok.pad_token_id)
            lab = torch.full((len(chunk), n), -100)
            att = torch.zeros((len(chunk), n), dtype=torch.long)
            for j, (x, y) in enumerate(chunk):
                ids[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y); att[j, :len(x)] = 1
            yield ids.cuda(), lab.cuda(), att.cuda()

    @torch.no_grad()
    def dev_loss():
        model.eval(); tot = n = 0
        for ids, lab, att in batches(dev, 8):
            tot += model(input_ids=ids, attention_mask=att, labels=lab).loss.item(); n += 1
        model.train(); return tot / max(n, 1)

    bs, accum = 8, 2
    steps = math.ceil(len(data) / bs / accum) * EPOCHS
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    log = [{"step": 0, "dev_loss": round(dev_loss(), 4)}]
    print(log[-1], flush=True)
    model.train(); step = 0
    for ep in range(EPOCHS):
        random.Random(ep).shuffle(data)
        for i, (ids, lab, att) in enumerate(batches(data, bs)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
            loss.backward()
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    print(f"epoch {ep+1} step {step}/{steps} loss {loss.item()*accum:.3f}", flush=True)
        log.append({"epoch": ep + 1, "step": step, "dev_loss": round(dev_loss(), 4)})
        print(log[-1], flush=True)

    model.eval(); torch.manual_seed(0)
    after = {q: answer(model, q) for q in test_questions}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # Save adapter weights + config directly (peft's save_pretrained also writes a model card that needs jinja2).
    import os
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    out = f"/out/adapter-{stamp}"; os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(model).items()}, f"{out}/adapter_model.safetensors")
    model.peft_config["default"].save_pretrained(out)
    vol.commit()
    return {"base": BASE, "adapter": f"timecapsule-lora:/adapter-{stamp}", "minutes": round((time.time() - t0) / 60, 1),
            "log": log, "before": before, "after": after}


@app.local_entrypoint()
def main():
    rd = lambda p: [json.loads(l) for l in open(HERE / p, encoding="utf-8")]
    train_rows, eval_rows = rd("train.jsonl"), rd("eval.jsonl")
    tq_path = HERE.parent / "registry" / "test-questions.json"
    tests = [q["q"] for q in json.load(open(tq_path, encoding="utf-8"))["questions"]] if tq_path.exists() else []
    tests += [r["question"] for r in eval_rows[:6]]
    print(f"{len(train_rows)} train, {len(eval_rows)} eval, {len(tests)} test questions")
    res = train.remote(train_rows, eval_rows, tests)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (HERE / f"results-{stamp}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# TimeCapsuleLLM: before vs after LoRA ({res['minutes']} min on {GPU})", "", "Dev loss: " +
          ", ".join(str(x["dev_loss"]) for x in res["log"]), ""]
    for q in tests:
        md += [f"## {q}", "", f"**Before:** {res['before'][q]}", "", f"**After:** {res['after'][q]}", ""]
    (HERE / f"results-{stamp}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"saved results-{stamp}.md; adapter in Modal volume: {res['adapter']}")
