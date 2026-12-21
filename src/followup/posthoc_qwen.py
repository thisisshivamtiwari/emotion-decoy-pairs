"""POST-HOC (not in the plan, written after seeing that Qwen passed 0 of 800 pairs): is the Qwen judge only
biased towards "Yes", or does it not separate pairs at all? Threshold-free check: for each property p, the AUC of
Qwen's P(Yes | "differ in p?") for pairs that targeted p against pairs that targeted another property (by design
the target property was the one asked to change). Same for Haiku's binary flag as a reference. Also the Haiku
judge's misses on the fresh audit, and audit-weighted Haiku numbers."""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
PROPS = ["specificity", "cause", "timing", "bodily", "context"]
o = pd.read_json("data/pairs_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"}).merge(
    pd.read_json("data/followup/qwen_stage1.jsonl", lines=True).drop(columns="prop"), on="pair_id")
f = pd.read_json("data/followup/pairs_fresh_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"}).merge(
    pd.read_json("data/followup/qwen_fresh.jsonl", lines=True).drop(columns="prop"), on="pair_id")
allp = pd.concat([o, f]); hj = allp.judge_changed.fillna("").str.split(",")
out = {"auc_target_vs_other": {}, "median_p_yes_on_target_pairs": {}, "median_p_yes_on_other_pairs": {}}
for p in PROPS:
    y = (allp.prop == p).values
    out["auc_target_vs_other"][p] = {"qwen_p_yes": round(roc_auc_score(y, allp[f"py_{p}"]), 3),
                                     "haiku_flag": round(roc_auc_score(y, hj.map(lambda l: p in l).astype(int)), 3)}
    out["median_p_yes_on_target_pairs"][p] = round(float(allp.loc[y, f"py_{p}"].median()), 3)
    out["median_p_yes_on_other_pairs"][p] = round(float(allp.loc[~y, f"py_{p}"].median()), 3)
out["median_p_yes_emotion"] = {p: round(float(allp.loc[allp.prop == p, "py_emotion"].median()), 3) for p in PROPS}
spec = allp.prop == "specificity"
out["auc_emotion_flag_specificity_vs_other"] = {"qwen_p_yes": round(roc_auc_score(spec, allp.py_emotion), 3),
                                               "haiku_flag": round(roc_auc_score(spec, hj.map(lambda l: "emotion" in l).astype(int)), 3)}
a = pd.read_csv("data/followup/audit_labels_fresh.csv").merge(f, on=["pair_id", "prop"])
miss = a[(a.audit_valid == 1) & ~a.c_isolation]
out["haiku_misses_on_fresh_audit"] = miss[["pair_id", "prop", "judge_changed"]].to_dict(orient="records")
fa = a[(a.audit_valid == 0) & a.c_isolation]
out["haiku_false_accepts_on_fresh_audit"] = fa[["pair_id", "prop", "note"]].to_dict(orient="records")
n_str = f.groupby(["prop", "pass_v2"]).size(); s_str = a.groupby(["prop", "pass_v2"]).size()
w = a.apply(lambda r: n_str[(r.prop, r.pass_v2)] / s_str[(r.prop, r.pass_v2)], axis=1).values
t = (a.audit_valid == 1).values; d = a.c_isolation.values
out["haiku_isolation_fresh_weighted"] = {"precision_%": round(100 * (w * (d & t)).sum() / (w * d).sum(), 1), "recall_%": round(100 * (w * (d & t)).sum() / (w * t).sum(), 1)}
json.dump(out, open("results/followup/posthoc_qwen.json", "w"), indent=1)
print(json.dumps(out, indent=1))
