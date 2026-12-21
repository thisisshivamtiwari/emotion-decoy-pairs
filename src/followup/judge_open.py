"""Cross-family isolation judge: Qwen2.5-1.5B-Instruct (4-bit, MLX), six yes/no questions per pair.
A property counts as changed if P("Yes") > P("No") at the first answer token. Isolation passes if the
target property is the only one judged changed. Usage: judge_open.py <pairs.jsonl> <out.jsonl>"""
import os, sys, time, json, pandas as pd
import mlx.core as mx
from mlx_lm import load
PROPS6 = {
 "specificity": "how specific or precise the emotional language is",
 "cause": "what triggered the feeling",
 "timing": "when it happened or how long it lasted",
 "bodily": "the bodily sensation described",
 "context": "where it happened or who was present",
 "emotion": "which emotion is felt, or its intensity",
}
inp, outp = sys.argv[1], sys.argv[2]
pairs = pd.read_json(inp, lines=True)
LOCK = "/Applications/Softwares/portfolio/.heavy.lock"
while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: time.sleep(30)
try:
    model, tok = load("mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    yes, no = tok.encode("Yes")[0], tok.encode("No")[0]
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    def prompt_ids(a, b, prop):
        msgs = [{"role": "system", "content": "You compare two short first-person descriptions of an emotional experience."},
                {"role": "user", "content": f"A: {a}\n\nB: {b}\n\nQuestion: do A and B differ in meaning in {PROPS6[prop]}? "
                                            "Ignore small wording changes that keep the meaning. Answer Yes or No."}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True)
    def p_yes_all(a, b):
        # the six prompts share everything up to the question, so the shared prefix is run once and the
        # KV cache is trimmed back after each question (same logits as six separate forward passes)
        ids = {p: prompt_ids(a, b, p) for p in PROPS6}
        L = 0
        while all(len(v) > L + 1 for v in ids.values()) and len({v[L] for v in ids.values()}) == 1: L += 1
        cache = make_prompt_cache(model)
        model(mx.array([ids["cause"][:L]]), cache=cache)
        out = {}
        for p, v in ids.items():
            logits = model(mx.array([v[L:]]), cache=cache)[0, -1]
            pr = mx.softmax(logits[mx.array([yes, no])].astype(mx.float32))
            out[p] = round(float(pr[0]), 4)
            trim_prompt_cache(cache, len(v) - L)
        return out
    rows, t0 = [], time.time()
    for k, r in enumerate(pairs.itertuples()):
        py = p_yes_all(r.true, r.decoy)
        changed = sorted(p for p, v in py.items() if v > 0.5)
        rows.append({"pair_id": int(r.Index), "prop": r.prop, **{f"py_{p}": v for p, v in py.items()},
                     "qwen_changed": ",".join(changed), "qwen_isolation": changed == [r.prop]})
        if k % 50 == 0: print(k, f"{time.time() - t0:.0f}s", flush=True)
finally:
    os.rmdir(LOCK)
pd.DataFrame(rows).to_json(outp, orient="records", lines=True)
print("done", len(rows), f"{time.time() - t0:.0f}s")
