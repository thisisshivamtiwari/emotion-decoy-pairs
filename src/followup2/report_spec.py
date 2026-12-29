"""Follow-up 2 report: Q1-Q5 from the README plan, figure, summary.json."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, cohen_kappa_score
spec = pd.read_json("data/followup2/spec_checked.jsonl", lines=True)
other = pd.read_json("data/followup2/other_intensity.jsonl", lines=True)
ll = pd.read_json("data/followup2/llama_intensity.jsonl", lines=True)
key = pd.read_csv("data/followup2/audit_key_spec.csv"); lab = pd.read_csv("data/followup2/audit_labels_spec.csv")
aud = key.merge(lab, on="blind_id").merge(spec, on=["arm", "pair_id"])
spec = spec.merge(ll[["arm", "pair_id", "llama_o1", "llama_o2", "llama_p_decoy_weaker"]], on=["arm", "pair_id"])
other = other.merge(ll[["arm", "pair_id", "llama_o1", "llama_o2", "llama_p_decoy_weaker"]], on=["arm", "pair_id"])

def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]
def rate(s): s = s.astype(bool); return {"pct": round(100 * s.mean(), 1), "k": int(s.sum()), "n": int(len(s)), "ci95": wilson(int(s.sum()), len(s))}
def prf(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool); tp = int((pred & truth).sum())
    return {"accepts": int(pred.sum()), "valid": int(truth.sum()), "n": int(len(pred)),
            "precision": rate(truth[pred]) if pred.any() else None, "recall": rate(pred[truth]) if truth.any() else None,
            "agreement_pct": round(100 * (pred == truth).mean(), 1)}

S = {"date": "2026-12-27"}
cols = ["c_length", "c_readability", "c_isolation", "pass_v2", "c_intensity", "c_intensity_lenient", "pass_v3", "identical"]
S["arms"] = {a: {c: rate(g[c]) for c in cols} for a, g in spec.groupby("arm")}
O = spec[spec.arm == "O"].set_index("pair_id").sort_index(); N = spec[spec.arm == "N"].set_index("pair_id").sort_index()
assert (O.index == N.index).all()
d = N.pass_v3.astype(int).values - O.pass_v3.astype(int).values
rng = np.random.default_rng(1227); boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
S["Q1"] = {"gap_pts": round(100 * d.mean(), 1), "boot95": [round(100 * np.percentile(boots, 2.5), 1), round(100 * np.percentile(boots, 97.5), 1)],
           "holds": bool(100 * d.mean() >= 20)}
# also the v2 gap and the intensity-only gap, for context
for c in ["pass_v2", "c_intensity", "c_isolation"]:
    S["Q1"][f"gap_{c}_pts"] = round(100 * (N[c].astype(int).values - O[c].astype(int).values).mean(), 1)
S["Q2"] = {"rule_v3": prf(aud.pass_v3, aud.audit_valid), "rule_v2": prf(aud.pass_v2, aud.audit_valid),
           "intensity_only": prf(aud.c_intensity, aud.audit_valid), "isolation_only": prf(aud.c_isolation, aud.audit_valid),
           "by_arm_valid": {a: rate(g.audit_valid) for a, g in aud.groupby("arm")}}
v3 = S["Q2"]["rule_v3"]
S["Q2"]["holds"] = bool(v3["accepts"] >= 5 and v3["precision"] and v3["precision"]["pct"] >= 80)
op = other[other.pass_v2]
S["Q3"] = {"false_alarm": rate(~op.c_intensity), "by_prop": {p: rate(~g.c_intensity) for p, g in op.groupby("prop")},
           "all_other_pairs_false_alarm": rate(~other.c_intensity)}
S["Q3"]["holds"] = bool(S["Q3"]["false_alarm"]["pct"] <= 15)
allc = pd.concat([spec[["int_o1", "int_o2", "int_consistent"]], other[["int_o1", "int_o2", "int_consistent"]]])
S["Q4"] = {"order_consistency": rate(allc.int_consistent),
           "kappa_o1_o2": round(cohen_kappa_score(allc.int_o1, allc.int_o2), 3),
           "answer_counts_o1": allc.int_o1.value_counts().to_dict(), "answer_counts_o2": allc.int_o2.value_counts().to_dict()}
S["Q4"]["holds"] = bool(S["Q4"]["order_consistency"]["pct"] >= 80)
lab5 = spec[spec.haiku_weaker_both | spec.c_intensity]
y = lab5.haiku_weaker_both.astype(int)
S["Q5"] = {"n": int(len(lab5)), "n_weaker": int(y.sum()), "n_same": int((1 - y).sum()),
           "auc": round(roc_auc_score(y, lab5.llama_p_decoy_weaker), 3) if 0 < y.sum() < len(y) else None,
           "llama_first_position_pref": round(float(((spec.llama_o1 + (1 - spec.llama_o2)) / 2).mean()), 3),
           "llama_order_agree_pct": round(100 * float(((spec.llama_o1 > .5) == (spec.llama_o2 > .5)).mean()), 1)}
S["Q5"]["holds"] = bool(S["Q5"]["auc"] is not None and S["Q5"]["auc"] >= 0.75)
_first_all = 100 * float(pd.concat([ll.llama_o1 > .5, ll.llama_o2 < .5]).mean())  # all 720 prompts (both orders)
S["Q5"]["note"] = ("llama_first_position_pref = mean probability on the first text (spec pairs); "
                   f"over all {2 * len(ll)} prompts it picks the first text {_first_all:.1f}% of the time")
# secondary, not pre-registered as a pass/fail line: Llama against the audit
a2 = aud.merge(ll[["arm", "pair_id", "llama_p_decoy_weaker"]], on=["arm", "pair_id"])
S["secondary"] = {"llama_auc_vs_audit_invalid": round(roc_auc_score(1 - a2.audit_valid, a2.llama_p_decoy_weaker), 3) if 0 < a2.audit_valid.sum() < len(a2) else None,
                  "isolation_test_retest_armO": {"agree_pct": round(100 * float((O.iso_f1 == O.c_isolation).mean()), 1),
                                                 "kappa": round(cohen_kappa_score(O.iso_f1, O.c_isolation), 3),
                                                 "pass_f1": int(O.iso_f1.sum()), "pass_today": int(O.c_isolation.sum())},
                  "haiku_weaker_both_by_arm": {a: rate(g.haiku_weaker_both) for a, g in spec.groupby("arm")},
                  "haiku_stronger_both_by_arm": {a: rate((g.int_o1 == "stronger") & (g.int_o2 == "stronger")) for a, g in spec.groupby("arm")},
                  "llama_mean_p_weaker": {**{f"spec_{a}": round(float(g.llama_p_decoy_weaker.mean()), 3) for a, g in spec.groupby("arm")},
                                          **{p: round(float(g.llama_p_decoy_weaker.mean()), 3) for p, g in other.groupby("prop")}}}
json.dump(S, open("results/followup2/summary.json", "w"), indent=1, default=str)
rows = []
for a, g in spec.groupby("arm"):
    rows.append({"arm": {"O": "old prompt", "N": "fixed-intensity prompt"}[a], **{c: round(100 * g[c].mean(), 1) for c in cols}})
pd.DataFrame(rows).to_csv("results/followup2/spec_pass_rates.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
lbl = ["length", "readability", "isolation", "rule v2", "same intensity\n(both orders)", "rule v3"]
cc = ["c_length", "c_readability", "c_isolation", "pass_v2", "c_intensity", "pass_v3"]
x = np.arange(len(cc)); w = .38
for k, (a, name, col) in enumerate([("O", "old prompt (follow-up 1)", "#9aa5b1"), ("N", "fixed-intensity prompt", "#2f6690")]):
    v = [100 * spec[spec.arm == a][c].mean() for c in cc]
    ax[0].bar(x + (k - .5) * w, v, w, label=name, color=col)
    for xi, vi in zip(x, v): ax[0].text(xi + (k - .5) * w, vi + 1, f"{vi:.0f}", ha="center", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels(lbl, fontsize=7); ax[0].set_ylabel("% of 60 specificity decoys"); ax[0].set_ylim(0, 110)
ax[0].legend(fontsize=7, frameon=False); ax[0].set_title("Specificity decoys, same 60 true texts", fontsize=9)
groups = [("spec O", spec[spec.arm == "O"]), ("spec N", spec[spec.arm == "N"])] + [(p, g) for p, g in other.groupby("prop")]
for k, (nm, g) in enumerate(groups):
    ax[1].scatter(np.full(len(g), k) + np.random.default_rng(k).uniform(-.18, .18, len(g)), g.llama_p_decoy_weaker, s=6,
                  c=np.where(g.haiku_weaker_both, "#c0392b", np.where(g.c_intensity, "#2f6690", "#bbbbbb")))
ax[1].axhline(.5, color="k", lw=.5, ls=":"); ax[1].set_xticks(range(len(groups))); ax[1].set_xticklabels([g[0] for g in groups], fontsize=7)
ax[1].set_ylabel("Llama-3.2-3B: P(decoy weaker)"); ax[1].set_title("Llama vs Haiku (red: Haiku says weaker in both orders,\nblue: same in both, grey: mixed)", fontsize=8)
plt.tight_layout(); plt.savefig("results/followup2/followup2.png", dpi=150)
print(json.dumps({k: S[k] for k in ["Q1", "Q3", "Q4", "Q5"]}, indent=1, default=str))
print(json.dumps(S["Q2"], indent=1, default=str)); print(json.dumps(S["secondary"], indent=1, default=str))
