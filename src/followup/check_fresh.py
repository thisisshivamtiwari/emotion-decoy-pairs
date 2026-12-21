"""Follow-up: the stage 1 checker (unchanged thresholds) run on the 300 fresh pairs, plus rule v2
(fixed in the README before generation): length and readability as before, cosine >= 0.70 with no upper
bound, sentiment reported only, isolation judge unchanged.

Stage 1 docstring follows. Matched-pair checker for single-property decoys.

Surface checks (decoy vs its true description), thresholds fixed before looking at results:
  length     word count within +/-10%
  readability |Flesch reading ease difference| <= 10
  sentiment  |VADER compound difference| <= 0.20
  similarity all-MiniLM-L6-v2 cosine in [0.70, 0.98] (changed, but not rewritten)
Isolation check: an LLM judge (Claude Haiku, blind to which property was targeted) lists which of
{specificity, cause, timing, bodily, context, emotion} differ; pass if it lists exactly the target.
"""
import json, sys, numpy as np, pandas as pd, textstat
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "src"); from llm import haiku
PROPS = ["specificity", "cause", "timing", "bodily", "context"]
d = pd.read_json("data/followup/descriptions_fresh.jsonl", lines=True)
pairs = pd.DataFrame([{"conv_id": r.conv_id, "emotion": r.emotion, "prop": p, "true": r.true, "decoy": getattr(r, p)} for r in d.itertuples() for p in PROPS])
pairs = pairs[pairs.decoy.notna() & (pairs.decoy.str.len() > 0)].reset_index(drop=True)
wc = lambda s: len(s.split())
pairs["len_ratio"] = pairs.decoy.map(wc) / pairs.true.map(wc)
pairs["flesch_diff"] = pairs.decoy.map(textstat.flesch_reading_ease) - pairs.true.map(textstat.flesch_reading_ease)
va = SentimentIntensityAnalyzer()
pairs["vader_diff"] = pairs.decoy.map(lambda s: va.polarity_scores(s)["compound"]) - pairs.true.map(lambda s: va.polarity_scores(s)["compound"])
pairs["c_length"] = pairs.len_ratio.between(0.9, 1.1)
pairs["c_readability"] = pairs.flesch_diff.abs() <= 10
pairs["c_sentiment"] = pairs.vader_diff.abs() <= 0.20
# blind isolation judge, 25 pairs per call, shuffled so the target property is not inferable from order
order = pairs.sample(frac=1, random_state=5).index.tolist()
def judge(idx):
    items = "\n\n".join(f"PAIR {j}\nA: {pairs.true[i]}\nB: {pairs.decoy[i]}" for j, i in enumerate(idx))
    prompt = ("Each pair has two first-person descriptions of an emotional experience. For each pair, list which of these properties "
              "DIFFER in meaning between A and B (ignore small wording changes that keep the meaning):\n"
              "- specificity: how specific/precise the emotional language is\n- cause: what triggered the feeling\n"
              "- timing: when it happened or how long it lasted\n- bodily: the bodily sensation described\n"
              "- context: where it happened or who was present\n- emotion: which emotion is felt, or its intensity\n\n"
              f"{items}\n\nReturn ONLY a JSON list with one list of property names per pair, in order.")
    for _ in range(3):
        res = haiku(prompt)
        if isinstance(res, list) and len(res) == len(idx) and all(isinstance(x, list) for x in res):
            return list(zip(idx, res))
    if len(idx) > 5:   # fall back to smaller chunks
        h = len(idx) // 2
        return judge(idx[:h]) + judge(idx[h:])
    raise RuntimeError("judge failed")
chunks = [order[i:i + 20] for i in range(0, len(order), 20)]
changed = {}
with ThreadPoolExecutor(3) as ex:
    for k, res in enumerate(ex.map(judge, chunks)):
        for i, props in res: changed[i] = sorted({str(p).lower() for p in props})
        print(f"judge {k + 1}/{len(chunks)}", flush=True)
pairs["judge_changed"] = pairs.index.map(lambda i: ",".join(changed[i]))
pairs["c_isolation"] = pairs.index.map(lambda i: changed[i] == [pairs.prop[i]])
import os, time
LOCK = "/Applications/Softwares/portfolio/.heavy.lock"
while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: time.sleep(30)
try:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    a = m.encode(pairs.true.tolist(), normalize_embeddings=True, batch_size=64); b = m.encode(pairs.decoy.tolist(), normalize_embeddings=True, batch_size=64)
    pairs["cosine"] = (a * b).sum(1)
finally:
    os.rmdir(LOCK)
pairs["c_similarity"] = pairs.cosine.between(0.70, 0.98)
pairs["pass_surface"] = pairs[["c_length", "c_readability", "c_sentiment", "c_similarity"]].all(1)
pairs["pass_all"] = pairs.pass_surface & pairs.c_isolation
pairs["c_sim_v2"] = pairs.cosine >= 0.70
pairs["pass_v2"] = pairs.c_length & pairs.c_readability & pairs.c_sim_v2 & pairs.c_isolation
pairs.to_json("data/followup/pairs_fresh_checked.jsonl", orient="records", lines=True)
print(pairs.groupby("prop")[["c_length", "c_readability", "c_sentiment", "c_similarity", "c_isolation", "pass_surface", "pass_all", "pass_v2"]].mean().round(3))
print("overall", pairs[["c_length", "c_readability", "c_sentiment", "c_similarity", "c_isolation", "pass_surface", "pass_all"]].mean().round(3).to_dict())
