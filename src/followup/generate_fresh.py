"""Fresh pairs for the follow-up: 60 EmpatheticDialogues TEST-split situations (stage 1 used train only),
same generator prompt and model as src/generate.py."""
import json, sys, random, pandas as pd
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src"); from llm import haiku
N, PER_CALL = 60, 5
PROPS = {
 "specificity": "how specific the emotional language is: make the feeling words vaguer or more generic (or, if already vague, more precise), keeping the same events, cause, time, body and setting",
 "cause": "what triggered the feeling: swap in a different but plausible trigger for the same emotion, keeping the setting, timing, bodily detail and wording style",
 "timing": "when it happened or how long the feeling lasted (e.g. last week -> years ago, a moment -> all day), keeping everything else",
 "bodily": "the bodily sensation described (e.g. tight chest -> shaky hands), keeping everything else",
 "context": "where it happened or who was present (place, people), keeping the trigger, timing, bodily detail and feeling",
}
ed = pd.read_csv("raw/ed/empatheticdialogues/test.csv", on_bad_lines="skip", usecols=["conv_id", "context", "prompt"]).drop_duplicates("conv_id")
ed["prompt"] = ed.prompt.str.replace("_comma_", ",")
ed = ed[ed.prompt.str.split().str.len().between(12, 60)]
old = set(pd.read_json("data/descriptions.jsonl", lines=True).conv_id)
ed = ed[~ed.conv_id.isin(old)]
rng = random.Random(1221)
emos = sorted(ed.context.unique()); picks = []
for e in emos:
    sub = ed[ed.context == e]; picks += sub.sample(min(2, len(sub)), random_state=rng.randint(0, 10**6)).to_dict("records")
rng.shuffle(picks); picks = picks[:N]
spec = "\n".join(f'- "{k}": change ONLY {v}' for k, v in PROPS.items())
def call(chunk):
    items = "\n".join(f'{i}. emotion="{r["context"]}"; situation="{r["prompt"]}"' for i, r in enumerate(chunk))
    prompt = f"""For each numbered item, write a first-person description (55-75 words) of how the person felt in that situation, as they might tell it to a friend. It must make the given emotion clear without naming it more than once, and must mention: the trigger, when it happened, one bodily sensation, and where/who was there.

Then write five DECOYS of that description. Each decoy changes exactly ONE property and keeps everything else identical in meaning, the same emotion, the same tone, and nearly the same length (within 10% of the word count):
{spec}

Items:
{items}

Return ONLY a JSON list, one object per item in order: {{"true": "...", "specificity": "...", "cause": "...", "timing": "...", "bodily": "...", "context": "..."}}"""
    for _ in range(3):
        res = haiku(prompt)
        if isinstance(res, list) and len(res) == len(chunk):
            return [{"conv_id": r["conv_id"], "emotion": r["context"], "situation": r["prompt"], **o} for r, o in zip(chunk, res)]
    raise RuntimeError("bad length")
chunks = [picks[i:i + PER_CALL] for i in range(0, len(picks), PER_CALL)]
out = []
with ThreadPoolExecutor(3) as ex:
    for i, res in enumerate(ex.map(call, chunks)):
        out += res; print(f"chunk {i + 1}/{len(chunks)}", flush=True)
pd.DataFrame(out).to_json("data/followup/descriptions_fresh.jsonl", orient="records", lines=True)
print(len(out), "descriptions")
