"""Follow-up 2, arm N: rewrite only the specificity decoy for the 60 follow-up 1 true descriptions,
with a prompt that holds the intensity of the feeling fixed. Same model (Claude Haiku) as before."""
import json, sys, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src"); from llm import haiku
PER_CALL = 5
d = pd.read_json("data/followup/descriptions_fresh.jsonl", lines=True)
recs = d[["conv_id", "emotion", "true"]].to_dict("records")
def call(chunk):
    items = "\n\n".join(f'{i}. emotion="{r["emotion"]}"\nTEXT: {r["true"]}' for i, r in enumerate(chunk))
    prompt = f"""Each numbered item is a first-person description of an emotional experience. Write ONE decoy for each that changes ONLY how specific the emotional language is: make the feeling words vaguer and more generic (or, if they are already vague, more precise).

Keep the feeling exactly as STRONG as in the original. A vaguer version of an intense feeling must still sound intense. For example, "I was absolutely furious" can become "I was completely, overwhelmingly worked up", but NOT "I was upset", because that is weaker. Do not soften or strengthen anything.

Keep everything else identical in meaning: the same emotion, the same trigger, the same timing, the same bodily sensation, the same place and people, the same tone, and nearly the same length (within 10% of the word count). Change as few words as you need.

Items:
{items}

Return ONLY a JSON list of strings, one decoy per item, in order."""
    for _ in range(3):
        res = haiku(prompt)
        if isinstance(res, list) and len(res) == len(chunk) and all(isinstance(x, str) and x.strip() for x in res):
            return [{"conv_id": r["conv_id"], "emotion": r["emotion"], "true": r["true"], "decoy": x.strip()} for r, x in zip(chunk, res)]
    raise RuntimeError("bad output")
chunks = [recs[i:i + PER_CALL] for i in range(0, len(recs), PER_CALL)]
out = []
with ThreadPoolExecutor(3) as ex:
    for i, res in enumerate(ex.map(call, chunks)):
        out += res; print(f"chunk {i + 1}/{len(chunks)}", flush=True)
pd.DataFrame(out).to_json("data/followup2/spec_new.jsonl", orient="records", lines=True)
print(len(out), "new specificity decoys")
