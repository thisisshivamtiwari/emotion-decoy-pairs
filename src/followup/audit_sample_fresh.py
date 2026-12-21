"""Draw the follow-up audit sample from the 300 fresh pairs: up to 5 per property that pass rule v2 and 5 that
fail it. Writes only pair_id and target property (no check results) and prints the texts in shuffled order, so
the audit is made from the texts alone. Labels go in data/followup/audit_labels_fresh.csv."""
import pandas as pd
p = pd.read_json("data/followup/pairs_fresh_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"})
parts = []
for ok in (True, False):
    for prop in ["specificity", "cause", "timing", "bodily", "context"]:
        sub = p[(p.pass_v2 == ok) & (p.prop == prop)]
        parts.append(sub.sample(min(5, len(sub)), random_state=21))
s = pd.concat(parts).sample(frac=1, random_state=22)
s[["pair_id", "prop"]].to_csv("data/followup/audit_sample_fresh.csv", index=False)
for r in s.itertuples():
    print(f"### {r.pair_id} target={r.prop}\nA: {r.true}\nB: {r.decoy}\n")
