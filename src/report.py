"""Pass-rate table and heatmap (property x check), plus the 60-pair audit comparison."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
PROPS = ["specificity", "cause", "timing", "bodily", "context"]
CHECKS = ["c_length", "c_readability", "c_sentiment", "c_similarity", "c_isolation", "pass_surface", "pass_all"]
NAMES = ["length\n±10%", "readability\n|ΔFlesch|≤10", "sentiment\n|ΔVADER|≤0.2", "similarity\ncos 0.70–0.98", "isolation\n(LLM judge)", "all 4\nsurface", "all\nchecks"]
p = pd.read_json("data/pairs_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"})
rates = (p.groupby("prop")[CHECKS].mean().loc[PROPS] * 100).round(1)
overall = (p[CHECKS].mean() * 100).round(1)

a = pd.read_csv("data/audit_labels.csv").drop(columns="pass_all").merge(p[["pair_id"] + CHECKS], on="pair_id")
valid = a.audit_valid == 1
def vs_audit(col):
    f = a[col].astype(bool)
    return {"flagged_ok": int(f.sum()), "precision_%": round(100 * valid[f].mean(), 1), "recall_%": round(100 * f[valid].mean(), 1),
            "agreement_%": round(100 * (f == valid).mean(), 1)}
false_rejects = a[valid & ~a.pass_all.astype(bool)]
summary = {"pairs": int(len(p)), "descriptions": int(p.conv_id.nunique()), "pass_rate_%": rates.to_dict(orient="index"), "overall_%": overall.to_dict(),
           "audit": {"pairs": int(len(a)), "valid": int(valid.sum()), "by_prop": a.groupby("prop").audit_valid.agg(["sum", "count"]).to_dict(orient="index"),
                     "all_checks_vs_audit": vs_audit("pass_all"), "isolation_only_vs_audit": vs_audit("c_isolation"),
                     "checks_failed_by_valid_rejects": {c: int((~false_rejects[c].astype(bool)).sum()) for c in CHECKS[:5]}},
           "cosine_above_0.98_%": round(100 * (p.cosine > 0.98).mean(), 1)}
json.dump(summary, open("results/summary.json", "w"), indent=1)
rates.assign(n=p.groupby("prop").size()).to_csv("results/pass_rates.csv")
print(rates.to_string()); print(overall.to_dict()); print(json.dumps(summary["audit"], indent=1))

fig, ax = plt.subplots(figsize=(9.2, 3.9))
m = np.vstack([rates.values, overall.values])
im = ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if m[i, j] > 60 else "#222")
ax.set_xticks(range(len(CHECKS))); ax.set_xticklabels(NAMES, fontsize=7.5)
ax.set_yticks(range(len(PROPS) + 1)); ax.set_yticklabels([f"{x} (n={int((p.prop == x).sum())})" for x in PROPS] + [f"all (n={len(p)})"], fontsize=8)
ax.axhline(len(PROPS) - 0.5, color="white", lw=2); ax.axvline(4.5, color="white", lw=2)
ax.set_title("% of LLM-written single-property decoys passing each check", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.025); fig.tight_layout(); fig.savefig("results/pass_heatmap.png", dpi=160)
