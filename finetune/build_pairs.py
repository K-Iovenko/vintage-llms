"""Build question-answer pairs for a chat LoRA on TimeCapsuleLLM v2 (London 1800-1875).

Method: instruction back-translation (Li et al., 2023, arXiv 2308.06259).
The ANSWER is always a real passage from the period corpus; only the QUESTION
is written afterwards (by an LLM or by hand). Questions carry no facts, so no
modern knowledge leaks into what the model learns to say.

Corpus: postgrammar/london-llm-1800 on Hugging Face (ODC-BY, Arrow shards,
column "text"). A few shards (~0.5 GB each) are enough for 3-5k pairs.

Stages:
  python build_pairs.py select  --shards DIR --out passages.jsonl [--limit N]
  python build_pairs.py prompts --passages passages.jsonl --out qgen_prompts.jsonl
  python build_pairs.py merge   --passages passages.jsonl --questions questions.jsonl --out train.jsonl

Training format (same wrapper the site uses at inference):
  "Question: <q>\nAnswer: <passage><eos>"
"""
import argparse
import glob
import hashlib
import json
import re
import sys

# Words that should not appear in 1800-1875 text. A hit usually means a later
# document or OCR junk slipped into the corpus, so the passage is dropped.
ANACHRONISMS = [
    "telephone", "radio", "television", "automobile", "motor car", "motorcar",
    "aeroplane", "airplane", "aircraft", "electricity bill", "cinema", "film star",
    "computer", "internet", "email", "e-mail", "nuclear", "atomic bomb", "vitamin",
    "penicillin", "antibiotic", "bicycle", "typewriter", "gramophone", "phonograph",
    "light bulb", "electric light", "x-ray", "world war", "soviet", "nazi",
    "hitler", "lenin", "edwardian", "twentieth century", "20th century", "covid",
    "copyright 19", "digitized by", "google", "www.", "http",
    # The HF corpus also holds later Canadian farm papers (London, Ontario),
    # e.g. "The Farmer's Advocate" (1866-1960s). Drop their tell-tale words.
    "farmer's advocate", "william weld", "canada", "ontario", "dollars",
    "silo", "silage", "tankage", "ammonium nitrate", "typhoid fly", "tick eradicat",
    "dominion", "province of", "manitoba", "toronto", "winnipeg", "montreal", "cents",
    "united states", "american", "experimental farm", "agricultural college", "dairy school",
    "cream separator", "tuberculin", "bacteri", "germ theory", "bordeaux mixture", "spraying",
    "gasoline", "tractor", "motor", "incubator", "stallion salesman",
    "munitions", "conscription", "railroad", "rural school", "photos", "harper's",
    "canadian", "western plantation", "express business",
    "colorado", "soy bean", "peanut", "oleo", "beef ring", "creamery", "cream", "vigor",
    "peach", "hog", "colony house", "barn", "fall wheat", "in the fall", "dam by", "imp.",
    "hamsun", "war time", "food supplies",
]
# North American spellings: London texts of the period use colour, labour, plough.
AMERICAN_RE = re.compile(r"\b(colou?r(?<!colour)|color(s|ed|ing)?|labor(s|ed|ing|er|ers)?|favor(s|ed|able)?|honor(s|ed|able)?|"
                         r"neighbor(s|hood)?|harbor|center|plow(s|ed|ing)?|fertilizer(s)?|ans\.)\b", re.I)
ANACHRONISM_RE = re.compile("|".join(re.escape(w) for w in ANACHRONISMS), re.I)

# Signals that a paragraph explains or advises, so it can answer a question.
EXPLAIN_RE = re.compile(
    r"\b(is|are|was|were) (a|an|the|said|called|made|known|found|used)\b|"
    r"\b(should|ought to|may be|must be|it is (?:said|thought|well known|necessary))\b|"
    r"\b(because|therefore|for this reason|the cause of|consists of)\b",
    re.I,
)

MIN_WORDS, MAX_WORDS = 60, 220

# A passage that opens with a pronoun or connective leans on text we cut off.
CONTEXT_STARTS = {"this", "these", "they", "it", "he", "she", "that", "those", "such",
                  "but", "and", "hence", "thus", "then", "so", "or", "nor", "yet", "his", "her", "their"}
# Common OCR misreads in 19th-century scans, plus running page headers like "44 THE FARMER'S MAGAZINE."
OCR_RE = re.compile(r"\b(tlie|tbe|aud|wliich|ihe|tiie|bave|bis|liis|wbich|tbat|resid t)\b|\b\d+ [A-Z][A-Z' ]{6,}\.", re.I)


def clean(p: str) -> str:
    p = re.sub(r"-\n(\w)", r"\1", p)        # re-join hyphenated line breaks
    p = re.sub(r"\s+", " ", p).strip()
    return p


def good_passage(p: str) -> bool:
    words = p.split()
    if not (MIN_WORDS <= len(words) <= MAX_WORDS):
        return False
    letters = sum(c.isalpha() for c in p)
    if letters / max(len(p), 1) < 0.75:      # tables, numbers, OCR noise
        return False
    if sum(w.isupper() and len(w) > 2 for w in words) > len(words) * 0.15:
        return False
    if not p[0].isupper() or p[-1] not in ".!?":
        return False
    if ANACHRONISM_RE.search(p) or OCR_RE.search(p) or AMERICAN_RE.search(p):
        return False
    if words[0].lower().strip(",;:") in CONTEXT_STARTS:
        return False
    return bool(EXPLAIN_RE.search(p))


def iter_texts(shard_dir: str, tokenizer_path: str = ""):
    """Yield (shard, text). The HF corpus is stored pre-tokenized (input_ids,
    2048-token windows, newlines lost), so decode with its tokenizer.json."""
    import pyarrow as pa
    tok = None
    for path in sorted(glob.glob(f"{shard_dir}/*.arrow")):
        with pa.memory_map(path) as src:
            try:
                table = pa.ipc.open_stream(src).read_all()
            except pa.ArrowInvalid:
                table = pa.ipc.open_file(src).read_all()
        if "text" in table.column_names:
            for t in table.column("text").to_pylist():
                yield path, t
        else:
            if tok is None:
                from tokenizers import Tokenizer  # pip install "tokenizers<1"
                tok = Tokenizer.from_file(tokenizer_path)
            ids = table.column("input_ids").to_pylist()
            for i in range(0, len(ids), 256):
                for t in tok.decode_batch(ids[i:i + 256]):
                    yield path, t


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
NOISE_RE = re.compile(r"[\^|_~*{}<>\\]|\.\.\.|\d{3,}|[a-z][A-Z]{2}|''")


def windows(text: str):
    """Paragraph breaks are lost, so cut the text into runs of whole sentences.
    The first and last pieces of a 2048-token window are usually cut mid-sentence."""
    sents = SENT_RE.split(re.sub(r"\s+", " ", text))[1:-1]
    buf, n = [], 0
    for s in sents:
        w = len(s.split())
        if NOISE_RE.search(s) or w < 4:
            buf, n = [], 0
            continue
        buf.append(s); n += w
        if n >= MIN_WORDS:
            yield " ".join(buf)
            buf, n = [], 0


def cmd_select(a):
    seen, n = set(), 0
    with open(a.out, "w", encoding="utf-8") as out:
        for path, text in iter_texts(a.shards, a.tokenizer):
            pieces = re.split(r"\n\s*\n", text) if "\n\n" in (text or "") else windows(text or "")
            for raw in pieces:
                p = clean(raw)
                if not good_passage(p):
                    continue
                h = hashlib.md5(p.lower().encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                out.write(json.dumps({"id": h[:12], "src": path.rsplit("/", 1)[-1], "passage": p}, ensure_ascii=False) + "\n")
                n += 1
                if a.limit and n >= a.limit:
                    print(f"{n} passages"); return
    print(f"{n} passages")


QGEN_PROMPT = """Below is a passage printed in London between 1800 and 1875.
Write ONE short question (max 20 words) that a reader of that time could have asked and that this passage answers.
Rules: plain wording; no names of people, places or things that the passage does not mention; nothing invented after 1875; do not quote the passage.
Reply with the question only.

Passage:
{passage}"""


def cmd_prompts(a):
    with open(a.passages, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            out.write(json.dumps({"id": r["id"], "prompt": QGEN_PROMPT.format(passage=r["passage"])}, ensure_ascii=False) + "\n")


def cmd_merge(a):
    passages = {json.loads(l)["id"]: json.loads(l) for l in open(a.passages, encoding="utf-8")}
    kept = dropped = 0
    with open(a.out, "w", encoding="utf-8") as out:
        for line in open(a.questions, encoding="utf-8"):
            q = json.loads(line)
            p = passages.get(q["id"])
            question = q["question"].strip()
            if not p or not question.endswith("?") or len(question.split()) > 25 or ANACHRONISM_RE.search(question):
                dropped += 1
                continue
            out.write(json.dumps({"id": q["id"], "text": f"Question: {question}\nAnswer: {p['passage']}"}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}, dropped {dropped}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--shards", required=True); s.add_argument("--out", required=True); s.add_argument("--limit", type=int, default=0); s.add_argument("--tokenizer", default="tokenizer.json")
    s = sub.add_parser("prompts"); s.add_argument("--passages", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("merge"); s.add_argument("--passages", required=True); s.add_argument("--questions", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"select": cmd_select, "prompts": cmd_prompts, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
