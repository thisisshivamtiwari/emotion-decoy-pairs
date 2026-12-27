"""Cross-family intensity judge: Llama-3.2-3B-Instruct (Meta, 4-bit, MLX). Forced choice, no "same" option:
"which text expresses the feeling more strongly? 1 or 2", asked in both orders. From P("1") vs P("2") at the first
answer token, p_decoy_weaker = mean(P(true stronger | true first), P(true stronger | decoy first))."""
import os, time, pandas as pd
import mlx.core as mx
from mlx_lm import load
spec = pd.read_json("data/followup2/spec_checked.jsonl", lines=True)
other = pd.read_json("data/followup2/other_intensity.jsonl", lines=True)
pairs = pd.concat([spec[["arm", "pair_id", "prop", "true", "decoy"]], other[["arm", "pair_id", "prop", "true", "decoy"]]], ignore_index=True)
LOCK = "/Applications/Softwares/portfolio/.heavy.lock"
while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: time.sleep(30)
try:
    model, tok = load("mlx-community/Llama-3.2-3B-Instruct-4bit")
    one, two = tok.encode("1", add_special_tokens=False)[0], tok.encode("2", add_special_tokens=False)[0]
    def p_first(t1, t2):
        msgs = [{"role": "system", "content": "You compare two short first-person descriptions of the same emotional experience."},
                {"role": "user", "content": f"Text 1: {t1}\n\nText 2: {t2}\n\nWhich text expresses the feeling more strongly (more intensely)? "
                                            "Judge intensity only, not how specific or detailed the wording is. Answer with 1 or 2."}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
        logits = model(mx.array([ids]))[0, -1]
        pr = mx.softmax(logits[mx.array([one, two])].astype(mx.float32))
        return float(pr[0])
    rows, t0 = [], time.time()
    for k, r in enumerate(pairs.itertuples()):
        a = p_first(r.true, r.decoy)          # P(true stronger), true first
        b = 1 - p_first(r.decoy, r.true)      # P(true stronger), decoy first
        rows.append({"arm": r.arm, "pair_id": int(r.pair_id), "prop": r.prop, "llama_o1": round(a, 4), "llama_o2": round(b, 4),
                     "llama_p_decoy_weaker": round((a + b) / 2, 4)})
        if k % 50 == 0: print(k, f"{time.time() - t0:.0f}s", flush=True)
finally:
    os.rmdir(LOCK)
pd.DataFrame(rows).to_json("data/followup2/llama_intensity.jsonl", orient="records", lines=True)
print("done", len(rows), f"{time.time() - t0:.0f}s")
