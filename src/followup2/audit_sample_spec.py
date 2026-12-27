"""Blind audit sample for follow-up 2: 20 specificity pairs per arm (fixed seed), shuffled, arm hidden.
Writes the texts only to audit_sample_spec.csv and the arm key to audit_key_spec.csv (not read before labelling)."""
import pandas as pd
o = pd.read_json("data/followup/pairs_fresh_checked.jsonl", lines=True); o["pair_id"] = o.index
o = o[o.prop == "specificity"][["pair_id", "true", "decoy"]].assign(arm="O")
n = pd.read_json("data/followup2/spec_new.jsonl", lines=True).merge(o[["pair_id"]].assign(conv_id=pd.read_json(
    "data/followup/pairs_fresh_checked.jsonl", lines=True).query("prop == 'specificity'").conv_id.values), on="conv_id")
n = n[["pair_id", "true", "decoy"]].assign(arm="N")
s = pd.concat([o.sample(20, random_state=2712), n.sample(20, random_state=2713)]).sample(frac=1, random_state=2714).reset_index(drop=True)
s["blind_id"] = [f"S{i:02d}" for i in range(len(s))]
s[["blind_id", "true", "decoy"]].to_csv("data/followup2/audit_sample_spec.csv", index=False)
s[["blind_id", "arm", "pair_id"]].to_csv("data/followup2/audit_key_spec.csv", index=False)
for r in s.itertuples():
    print(f"--- {r.blind_id}\nA: {r.true}\nB: {r.decoy}\n")
