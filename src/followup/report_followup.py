"""Follow-up report: rule v1 vs v2 on the 300 fresh pairs, the Qwen (other-family) judge against the two
audits and against the Haiku judge. Writes results/followup/summary.json, pass_rates_fresh.csv and
followup.png."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
PROPS = ["specificity", "cause", "timing", "bodily", "context"]
rng = np.random.default_rng(0)
def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
def pr(dec, truth):
    dec, truth = np.asarray(dec, bool), np.asarray(truth, bool)
    tp, fp, fn = (dec & truth).sum(), (dec & ~truth).sum(), (~dec & truth).sum()
    return {"accepts": int(dec.sum()), "precision_%": round(100 * tp / max(tp + fp, 1), 1), "precision_ci": wilson(tp, tp + fp),
            "recall_%": round(100 * tp / max(tp + fn, 1), 1), "recall_ci": wilson(tp, tp + fn),
            "agreement_%": round(100 * (dec == truth).mean(), 1)}
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return round((po - pe) / (1 - pe), 3)
S = {}
# fresh pairs
f = pd.read_json("data/followup/pairs_fresh_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"})
qf = pd.read_json("data/followup/qwen_fresh.jsonl", lines=True)
f = f.merge(qf.drop(columns="prop"), on="pair_id")
cols = ["c_length", "c_readability", "c_sentiment", "c_similarity", "c_sim_v2", "c_isolation", "qwen_isolation", "pass_all", "pass_v2"]
rates = (100 * f.groupby("prop")[cols].mean()).round(1).loc[PROPS]
rates.loc["all 300"] = (100 * f[cols].mean()).round(1)
rates.to_csv("results/followup/pass_rates_fresh.csv")
S["fresh_pairs"] = len(f)
S["fresh_pass_rates_%"] = rates.to_dict(orient="index")
S["fresh_pass_ci"] = {r: {"pass_all": wilson(f[f.prop == r].pass_all.sum() if r in PROPS else f.pass_all.sum(), (f.prop == r).sum() if r in PROPS else len(f)),
                          "pass_v2": wilson(f[f.prop == r].pass_v2.sum() if r in PROPS else f.pass_v2.sum(), (f.prop == r).sum() if r in PROPS else len(f))} for r in PROPS + ["all"]}
# P1
above = (f.cosine > 0.98)
S["P1_cosine_above_0.98_%"] = {"fresh": round(100 * above.mean(), 1), "fresh_ci": wilson(above.sum(), len(f)),
                               "by_prop": (100 * f.assign(a=above).groupby("prop").a.mean()).round(1).to_dict()}
S["P1_holds"] = bool(above.mean() >= 0.15)
# P2: fresh audit
a = pd.read_csv("data/followup/audit_labels_fresh.csv").merge(f, on=["pair_id", "prop"])
truth = a.audit_valid == 1
S["fresh_audit"] = {"pairs": len(a), "valid": int(truth.sum()),
                    "v1_all_checks": pr(a.pass_all, truth), "v2": pr(a.pass_v2, truth),
                    "haiku_isolation_only": pr(a.c_isolation, truth), "qwen_isolation_only": pr(a.qwen_isolation, truth)}
# weighted (inverse sampling probability per prop x v2 stratum), as a check on the stratified sample
n_str = f.groupby(["prop", "pass_v2"]).size(); s_str = a.groupby(["prop", "pass_v2"]).size()
w = a.apply(lambda r: n_str[(r.prop, r.pass_v2)] / s_str[(r.prop, r.pass_v2)], axis=1).values
def wrec(dec): return round(100 * (w * (dec & truth)).sum() / (w * truth).sum(), 1)
def wprec(dec): return round(100 * (w * (dec & truth)).sum() / (w * dec).sum(), 1)
S["fresh_audit_weighted"] = {k: {"precision_%": wprec(a[c].values), "recall_%": wrec(a[c].values)} for k, c in [("v1_all_checks", "pass_all"), ("v2", "pass_v2")]}
v = a[truth]; diffs = []
for _ in range(2000):
    s = v.sample(len(v), replace=True, random_state=int(rng.integers(1e9)))
    diffs.append(100 * (s.pass_v2.mean() - s.pass_all.mean()))
S["P2_recall_gain_points"] = {"point": round(100 * (v.pass_v2.mean() - v.pass_all.mean()), 1), "ci95": [round(float(np.percentile(diffs, 2.5)), 1), round(float(np.percentile(diffs, 97.5)), 1)]}
S["P2_holds"] = bool(S["P2_recall_gain_points"]["point"] >= 15 and S["fresh_audit"]["v2"]["precision_%"] >= S["fresh_audit"]["v1_all_checks"]["precision_%"] - 10)
# P3
v2r = rates.loc[PROPS, "pass_v2"]
S["P3_lowest_v2_prop"] = v2r.idxmin(); S["P3_holds"] = bool(v2r.idxmin() == "specificity")
# P4: Qwen vs both audits
o = pd.read_json("data/pairs_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"})
qo = pd.read_json("data/followup/qwen_stage1.jsonl", lines=True)
o = o.merge(qo.drop(columns="prop"), on="pair_id")
ao = pd.read_csv("data/audit_labels.csv")[["pair_id", "audit_valid"]].merge(o, on="pair_id")
both = pd.concat([ao.assign(set="stage1"), a.assign(set="fresh")])
tb = both.audit_valid == 1
S["P4_audits_pooled"] = {"pairs": len(both), "valid": int(tb.sum()), "qwen_isolation": pr(both.qwen_isolation, tb), "haiku_isolation": pr(both.c_isolation, tb)}
S["P4_by_audit"] = {k: {"qwen_isolation": pr(g.qwen_isolation, g.audit_valid == 1), "haiku_isolation": pr(g.c_isolation, g.audit_valid == 1)} for k, g in both.groupby("set")}
q = S["P4_audits_pooled"]["qwen_isolation"]
S["P4_holds"] = bool(q["precision_%"] >= 70 and q["recall_%"] >= 70)
allp = pd.concat([o.assign(set="stage1"), f.assign(set="fresh")])
S["judges_agreement"] = {"pairs": len(allp), "isolation_kappa": kappa(allp.qwen_isolation, allp.c_isolation),
                         "isolation_agree_%": round(100 * (allp.qwen_isolation == allp.c_isolation).mean(), 1),
                         "qwen_isolation_pass_%": round(100 * allp.qwen_isolation.mean(), 1), "haiku_isolation_pass_%": round(100 * allp.c_isolation.mean(), 1)}
# per property: how often each judge says each property changed (all 800)
hj = allp.judge_changed.fillna("").str.split(",")
S["changed_flags_%"] = {}
for p in PROPS:
    g = allp[allp.prop == p]; hg = hj[allp.prop == p]
    S["changed_flags_%"][p] = {"qwen_n_props_mean": round(float(g.qwen_changed.fillna("").map(lambda s: len([x for x in s.split(",") if x])).mean()), 2),
                               "haiku_n_props_mean": round(float(hg.map(lambda l: len([x for x in l if x])).mean()), 2),
                               "qwen_says_target_%": round(100 * g.qwen_changed.fillna("").str.split(",").map(lambda l: p in l).mean(), 1),
                               "haiku_says_target_%": round(100 * hg.map(lambda l: p in l).mean(), 1),
                               "qwen_says_emotion_%": round(100 * g.qwen_changed.fillna("").str.split(",").map(lambda l: "emotion" in l).mean(), 1),
                               "haiku_says_emotion_%": round(100 * hg.map(lambda l: "emotion" in l).mean(), 1)}
json.dump(S, open("results/followup/summary.json", "w"), indent=1, default=str)
print(json.dumps(S, indent=1, default=str))
# figure: v1 vs v2 pass rate per property on fresh pairs
fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
x = np.arange(len(PROPS)); bw = 0.36
for i, (c, lab, col) in enumerate([("pass_all", "rule v1 (stage 1 checker)", "#2a78d6"), ("pass_v2", "rule v2 (no upper similarity bound, no sentiment gate)", "#eb6834")]):
    vals = rates.loc[PROPS, c].values
    bars = ax.bar(x + (i - 0.5) * (bw + 0.02), vals, bw, color=col, label=lab)
    for xi, vv in zip(x + (i - 0.5) * (bw + 0.02), vals): ax.text(xi, vv + 1.5, f"{vv:.0f}", ha="center", va="bottom", fontsize=8, color="#333")
ax.set_xticks(x, PROPS); ax.set_ylim(0, 110); ax.set_ylabel("% of fresh decoys passing")
ax.set_title("300 fresh pairs: share passing each rule, by target property", fontsize=10, loc="left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.tight_layout(); fig.savefig("results/followup/followup.png")
