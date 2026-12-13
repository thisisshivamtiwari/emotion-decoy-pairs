"""Draw the 60-pair audit sample: 30 that passed every check and 30 that failed at least one,
6 per property in each half. Prints them for reading; audit labels go in data/audit_labels.csv."""
import pandas as pd
p = pd.read_json("data/pairs_checked.jsonl", lines=True).reset_index().rename(columns={"index": "pair_id"})
parts = []
for ok in (True, False):
    for prop in ["specificity", "cause", "timing", "bodily", "context"]:
        sub = p[(p.pass_all == ok) & (p.prop == prop)]
        parts.append(sub.sample(min(6, len(sub)), random_state=11))
s = pd.concat(parts).sample(frac=1, random_state=12)
s[["pair_id", "prop", "pass_all"]].to_csv("data/audit_sample.csv", index=False)
for r in s.itertuples():
    print(f"### {r.pair_id} target={r.prop}\nA: {r.true}\nB: {r.decoy}\n")
