"""Follow-up 2 checks (fixed in the README before running).
- Surface checks and rule v2 for arm O (follow-up 1 specificity decoys) and arm N (fixed-intensity prompt).
- Isolation judge re-run on both arms together, shuffled, unchanged follow-up 1 prompt.
- Intensity judge (Claude Haiku): which text expresses the feeling more intensely, A, B or same; every pair in
  both orders. Run on both specificity arms and on the 240 non-specificity follow-up 1 pairs.
- Rule v3 = rule v2 + both orders say "same"."""
import json, os, sys, time, random, numpy as np, pandas as pd, textstat
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src"); from llm import haiku
f1 = pd.read_json("data/followup/pairs_fresh_checked.jsonl", lines=True)
f1["pair_id"] = f1.index
old = f1[f1.prop == "specificity"].copy(); old["arm"] = "O"
new = pd.read_json("data/followup2/spec_new.jsonl", lines=True); new["arm"] = "N"; new["prop"] = "specificity"
new = new.merge(old[["conv_id", "pair_id"]], on="conv_id")   # pair_id = the arm O pair with the same true text
spec = pd.concat([old[["pair_id", "conv_id", "emotion", "arm", "prop", "true", "decoy", "c_isolation", "pass_v2"]]
                  .rename(columns={"c_isolation": "iso_f1", "pass_v2": "pass_v2_f1"}),
                  new[["pair_id", "conv_id", "emotion", "arm", "prop", "true", "decoy"]]], ignore_index=True)
wc = lambda s: len(s.split())
spec["len_ratio"] = spec.decoy.map(wc) / spec.true.map(wc)
spec["flesch_diff"] = spec.decoy.map(textstat.flesch_reading_ease) - spec.true.map(textstat.flesch_reading_ease)
va = SentimentIntensityAnalyzer()
spec["vader_diff"] = spec.decoy.map(lambda s: va.polarity_scores(s)["compound"]) - spec.true.map(lambda s: va.polarity_scores(s)["compound"])
spec["c_length"] = spec.len_ratio.between(0.9, 1.1)
spec["c_readability"] = spec.flesch_diff.abs() <= 10
spec["identical"] = spec.decoy.str.strip() == spec.true.str.strip()

def batched(idx, fn, size, label):
    chunks = [idx[i:i + size] for i in range(0, len(idx), size)]
    out = {}
    with ThreadPoolExecutor(3) as ex:
        for k, res in enumerate(ex.map(fn, chunks)):
            out.update(res); print(f"{label} {k + 1}/{len(chunks)}", flush=True)
    return out

# isolation judge, same prompt as follow-up 1
def iso(idx):
    items = "\n\n".join(f"PAIR {j}\nA: {spec.true[i]}\nB: {spec.decoy[i]}" for j, i in enumerate(idx))
    prompt = ("Each pair has two first-person descriptions of an emotional experience. For each pair, list which of these properties "
              "DIFFER in meaning between A and B (ignore small wording changes that keep the meaning):\n"
              "- specificity: how specific/precise the emotional language is\n- cause: what triggered the feeling\n"
              "- timing: when it happened or how long it lasted\n- bodily: the bodily sensation described\n"
              "- context: where it happened or who was present\n- emotion: which emotion is felt, or its intensity\n\n"
              f"{items}\n\nReturn ONLY a JSON list with one list of property names per pair, in order.")
    for _ in range(3):
        res = haiku(prompt)
        if isinstance(res, list) and len(res) == len(idx) and all(isinstance(x, list) for x in res):
            return {i: sorted({str(p).lower() for p in r}) for i, r in zip(idx, res)}
    if len(idx) > 5:
        h = len(idx) // 2; return {**iso(idx[:h]), **iso(idx[h:])}
    raise RuntimeError("iso failed")
changed = batched(spec.sample(frac=1, random_state=27).index.tolist(), iso, 20, "isolation")
spec["judge_changed"] = spec.index.map(lambda i: ",".join(changed[i]))
spec["c_isolation"] = spec.index.map(lambda i: changed[i] == ["specificity"])

LOCK = "/Applications/Softwares/portfolio/.heavy.lock"
while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: time.sleep(30)
try:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    a = m.encode(spec.true.tolist(), normalize_embeddings=True, batch_size=64); b = m.encode(spec.decoy.tolist(), normalize_embeddings=True, batch_size=64)
    spec["cosine"] = (a * b).sum(1)
finally:
    os.rmdir(LOCK)
spec["pass_v2"] = spec.c_length & spec.c_readability & (spec.cosine >= 0.70) & spec.c_isolation

# intensity judge on spec arms + the 240 non-specificity follow-up 1 pairs, both orders
other = f1[f1.prop != "specificity"][["pair_id", "conv_id", "emotion", "prop", "true", "decoy", "pass_v2"]].copy(); other["arm"] = "F1"
allp = pd.concat([spec[["pair_id", "conv_id", "emotion", "arm", "prop", "true", "decoy"]], other.drop(columns="pass_v2")], ignore_index=True)
items = [(i, o) for i in allp.index for o in (1, 2)]   # o=1: A=true, B=decoy; o=2: A=decoy, B=true
random.Random(1227).shuffle(items)
def inten(chunk):
    def ab(i, o): return (allp.true[i], allp.decoy[i]) if o == 1 else (allp.decoy[i], allp.true[i])
    body = "\n\n".join(f"PAIR {j}\nA: {ab(i, o)[0]}\nB: {ab(i, o)[1]}" for j, (i, o) in enumerate(chunk))
    prompt = ("Each pair has two first-person descriptions of the same emotional experience. For each pair, decide which text "
              "expresses the feeling more INTENSELY (more strongly). Answer \"A\", \"B\", or \"same\" if the difference in intensity is "
              "negligible. Judge intensity only, not how specific, vivid or detailed the wording is.\n\n"
              f"{body}\n\nReturn ONLY a JSON list of answers (\"A\", \"B\" or \"same\"), one per pair, in order.")
    for _ in range(3):
        res = haiku(prompt)
        if isinstance(res, list) and len(res) == len(chunk):
            ans = [str(x).strip().lower() for x in res]
            if all(x in ("a", "b", "same") for x in ans):
                out = {}
                for (i, o), x in zip(chunk, ans):
                    if x == "same": v = "same"
                    else: v = "stronger" if (x == "b") == (o == 1) else "weaker"   # decoy relative to true
                    out[(i, o)] = v
                return out
    if len(chunk) > 5:
        h = len(chunk) // 2; return {**inten(chunk[:h]), **inten(chunk[h:])}
    raise RuntimeError("intensity failed")
iv = batched(items, inten, 20, "intensity")
allp["int_o1"] = allp.index.map(lambda i: iv[(i, 1)]); allp["int_o2"] = allp.index.map(lambda i: iv[(i, 2)])
allp["int_consistent"] = allp.int_o1 == allp.int_o2
allp["c_intensity"] = (allp.int_o1 == "same") & (allp.int_o2 == "same")
allp["c_intensity_lenient"] = (allp.int_o1 == "same") | (allp.int_o2 == "same")
allp["haiku_weaker_both"] = (allp.int_o1 == "weaker") & (allp.int_o2 == "weaker")
key = ["arm", "pair_id"]
spec = spec.merge(allp[key + ["int_o1", "int_o2", "int_consistent", "c_intensity", "c_intensity_lenient", "haiku_weaker_both"]], on=key)
spec["pass_v3"] = spec.pass_v2 & spec.c_intensity
other = other.merge(allp[key + ["int_o1", "int_o2", "int_consistent", "c_intensity", "c_intensity_lenient", "haiku_weaker_both"]], on=key)
spec.to_json("data/followup2/spec_checked.jsonl", orient="records", lines=True)
other.to_json("data/followup2/other_intensity.jsonl", orient="records", lines=True)
print(spec.groupby("arm")[["c_length", "c_readability", "c_isolation", "pass_v2", "c_intensity", "pass_v3"]].mean().round(3))
print("false alarms on other v2 passes:", round(1 - other[other.pass_v2].c_intensity.mean(), 3), "n", int(other.pass_v2.sum()))
print("order consistency (all):", round(pd.concat([spec.int_consistent, other.int_consistent]).mean(), 3))
