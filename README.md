# emotion-decoy-pairs

To test whether an AI system really understands a description of someone's emotional experience,
you can show it the true description next to a **decoy** that differs in exactly one property
(the cause, the timing, a bodily sensation, the setting, or how specific the feeling words are)
and see whether it notices. That only works if the decoys are well controlled. A decoy that is
also shorter, more negative or easier to read can be spotted from surface cues alone.

This is a one-day pilot I built before applying to Dr Benjamin Tag's UNSW Taste of Research
project *"Controlled Decoy Generation for Evaluating AI Descriptions of Human Emotion"*. The
project asks for LLM-written emotion descriptions, single-property decoys and an automated
matched-pair checker. Here I build a small version of that pipeline and measure how often
LLM-made decoys actually pass such a checker. It sits next to his group's work on LLM-drafted
emotion annotations that an analyst then checks: Kuang et al., *An LLM-Assisted Toolkit for
Inspectable Multimodal Emotion Data Annotation* (arXiv:2603.02569, 2026).

> **Follow-ups at a glance, latest first.** The stage 1 numbers below are kept as they were.
>
> - *27 Dec:* a fixed-intensity prompt cut "weaker" specificity decoys from 88% to 32%, but 28% came out stronger instead. An "A, B or same?" intensity judge was unusable; a small Llama model asked in both orders did track intensity (added afterwards). See [Follow-up 2](#follow-up-2-27-december-2026-specificity-at-fixed-intensity-and-a-direct-intensity-check).
> - *21 Dec:* on 300 fresh pairs, dropping the upper similarity limit and the sentiment gate doubled the usable decoys (35% to 71%) at the same precision, except for specificity. A small open judge from another family (Qwen 1.5B) failed, and my original judge accepted 22 of 28 valid pairs in the fresh audit, not all of them. See [Follow-up](#follow-up-21-december-2026-a-judge-from-another-model-family-and-the-new-similarity-rule-on-fresh-pairs).

## Setup

- **Situations.** 100 situations from EmpatheticDialogues (Rashkin et al., ACL 2019) training
  split, spread across all 32 emotion labels. Each one has an emotion label and a
  one-to-two-sentence situation written by a crowd worker.
- **Descriptions (`src/generate.py`).** Claude Haiku writes:
  - a 55-75-word first-person "true" description that mentions the trigger, the timing, one
    bodily sensation and the setting;
  - five decoys, each told to change only one of: specificity, cause, timing, bodily detail or
    context.

  That gives 500 pairs, from 20 calls of 5 situations each.
- **Checker (`src/check.py`).** Thresholds were fixed before looking at the results.
  - **length:** word count within plus or minus 10%;
  - **readability:** Flesch reading-ease difference of 10 or less (textstat);
  - **sentiment:** VADER compound difference of 0.20 or less;
  - **similarity:** all-MiniLM-L6-v2 cosine between 0.70 and 0.98 (changed, but not rewritten);
  - **isolation:** a separate Claude Haiku call, blind to the target, lists which of
    {specificity, cause, timing, bodily, context, emotion} differ between the two texts. The pair
    passes only if exactly the target property is listed.
- **Audit.** 58 pairs: 28 that passed every check and 30 that failed at least one, with 6 per
  property in each half (only 4 specificity decoys passed, so that cell has 4). Labels and a
  one-line reason for every invalid pair are in `data/audit_labels.csv`. Each pair was judged valid or invalid as a single-property decoy. **The
  audit was done by the AI coding assistant I used for this pilot (Claude) reading each pair
  against the definitions, not by a human.** Treat it as a second opinion on the checker, not as
  ground truth.

## Results

500 decoys from 100 true descriptions (`results/pass_rates.csv`, `results/summary.json`):

| property | length | readability | sentiment | similarity | isolation (LLM) | all 4 surface | all checks |
|---|---|---|---|---|---|---|---|
| specificity | 85% | 83% | 60% | 93% | 10% | 38% | **4%** |
| cause | 92% | 97% | 78% | 81% | 59% | 59% | **37%** |
| timing | 99% | 100% | 97% | 25% | 95% | 22% | **20%** |
| bodily | 100% | 100% | 78% | 76% | 97% | 61% | **59%** |
| context | 97% | 100% | 89% | 65% | 88% | 56% | **48%** |
| all 500 | 95% | 96% | 80% | 68% | 70% | 47% | **34%** |

![pass rates](results/pass_heatmap.png)

Audit of 58 pairs against the checker:

| decision rule | pairs it accepts | precision vs audit | recall vs audit | agreement |
|---|---|---|---|---|
| all checks | 28 | 86% | 55% | 59% |
| isolation judge only | 50 | 88% | 100% | 90% |

What I learned:

1. **Only a third of LLM-written decoys passed every check.** Bodily-detail edits were the
   easiest to control (59%). Specificity edits almost never passed (4%).
2. **Specificity is the hard property.** When asked to make the feeling words vaguer, the model
   nearly always made the feeling weaker as well ("absolutely furious" became "bad"). The
   isolation judge caught this: it said the emotion or its intensity changed in 86% of
   specificity pairs. In the audit, only 1 of 10 specificity decoys was a clean single-property
   edit. A usable specificity decoy probably needs a separate intensity control, or a prompt that
   changes specificity at fixed intensity.
3. **The similarity band was the wrong check for minimal edits.** 29% of all decoys had cosine
   above 0.98, mostly because the edit was tiny ("when" became "in the weeks after"). Those are
   exactly the decoys you want. Of the 20 audited pairs that were valid but failed, 14 failed only
   or partly on similarity and 7 on sentiment. Timing edits passed the isolation judge 95% of the
   time but the similarity band only 25% of the time.
4. **The blind LLM isolation check did most of the useful work.** On its own it accepted every
   valid pair in the audit, at 88% precision. My next version would keep it, keep length and
   readability as guards, drop the upper cosine bound, and replace the fixed sentiment threshold
   with one scaled to the target property.

   *Follow-up, 21 December 2026:* on 300 fresh pairs the judge-only recall of 100% did not hold (79% on a
   new audit), and a 1.5B judge from another family failed completely. Rule v2 doubled the usable decoys
   except for specificity. See the follow-up section below.

   *Follow-up 2, 27 December 2026:* a prompt that asked for vaguer words at the same strength cut the "weaker"
   decoys from 88% to 32%, but 28% came out stronger instead. An "A, B or same?" intensity judge turned out
   unusable as a gate. See follow-up 2 below.

## Limitations

- **Correction, 17 December 2026.** The Claude calls on this page went through a Claude Code account that adds its own
  standing instructions to every request, on top of the prompt shown here. They ask for caution and for checking
  things. This page did not say so before. Both the generator and the isolation judge were Claude Haiku, so the
  wording of the pairs and the pass rates may differ from what the model does by default. Nothing has been re-run.
- The audit is a second LLM opinion (the coding assistant), not human ground truth, and it is
  only 58 pairs.
- One generator (Claude Haiku) and one judge from the same model family. The judge may share
  the generator's blind spots.
- I did not use WESAD, which the project description mentions; all situations come from
  EmpatheticDialogues.
- The thresholds were fixed before the run and not tuned. That is deliberate, but it is also
  why the similarity band turned out to be badly placed.

## Follow-up, 21 December 2026: a judge from another model family, and the new similarity rule on fresh pairs

The results above stay as they were. This section adds new files only (`src/followup/`,
`data/followup/`, `results/followup/`).

### Plan (written before any new pair was generated or scored)

Two gaps from the limitations above:

1. Both the generator and the isolation judge were Claude. Does a judge from a different model
   family make the same calls?
2. I proposed a new decision rule after seeing the stage 1 results. Does it hold on pairs it has
   never seen?

**New pairs.** 60 situations from the EmpatheticDialogues **test** split (stage 1 used only the
training split, so no situation repeats), about 2 per emotion label, fixed seed. Same generator
prompt and model as stage 1 (Claude Haiku), so 300 new pairs.

**Rule v1** is the stage 1 checker, unchanged. **Rule v2**, fixed now:
- length within plus or minus 10% and Flesch difference of 10 or less (unchanged);
- cosine similarity of at least 0.70, with **no upper bound**;
- sentiment is reported but no longer decides anything;
- the blind Claude Haiku isolation judge must list exactly the target property (unchanged prompt).

**Second judge.** Qwen2.5-1.5B-Instruct (Alibaba, 4-bit, run locally with MLX). A 1.5B model
cannot reliably return a list for 20 pairs at once, so it gets six yes/no questions per pair
("do A and B differ in <property>?"). I read the probability of "Yes" against "No" at the first
answer token, and count the property as changed if "Yes" is more likely. The pair passes
isolation if the target property is the only "Yes". It judges all 500 stage 1 pairs and the 300
new ones. The question format differs from the Haiku judge, so a difference between the two
judges is partly format, not only model family. I will say that wherever I compare them.

**Audit of the new pairs.** 50 pairs: 5 per property that pass rule v2 and 5 that fail it
(fewer if a cell is short). As in stage 1, the audit is done by the AI coding assistant (Claude),
not by a person. It labels each pair as a valid or invalid single-property decoy from the texts
and the target property only, before seeing any check result.

**What I expect, and what counts as failure:**

| | prediction | fails if |
|---|---|---|
| P1 | the 0.98 upper bound again rejects many good minimal edits | fewer than 15% of new decoys are above 0.98 (stage 1: 29%) |
| P2 | rule v2 keeps more of the valid pairs than v1 without letting in many bad ones | on the new audit, v2 recall is not at least 15 points above v1, or v2 precision is more than 10 points below v1 |
| P3 | specificity stays the hardest property | specificity does not have the lowest v2 pass rate |
| P4 | a small judge from another family is usable as a second opinion | Qwen isolation has under 70% precision or under 70% recall against the audits (58 old + 50 new) |

I will also report how often the Qwen and Haiku isolation decisions agree (Cohen's kappa over all
800 pairs; under 0.40 means they disagree a lot). Intervals are 95% Wilson intervals, and for the
v1 against v2 recall gap a paired bootstrap over audited pairs. Results go below the plan,
including any prediction that fails.

### Results (run 21 December 2026, 02:50 to 03:25 UK)

**First, a result that does not match stage 1.** In stage 1 the Haiku isolation judge, on its own, accepted
every valid pair in the audit (recall 100%, precision 88%). On the fresh audit it accepted 22 of 28 valid pairs
(recall 79%, 95% interval 61 to 90) at 81% precision (63 to 92). Re-weighted to the full 300 pairs (the
sample was stratified by rule v2) it is 95% recall and 98% precision, so the in-sample figures understate it.
Either way, "it accepted every valid pair" was a property of that sample, not of the judge. Its six misses are
borderline: it counted "smashed my toe" becoming "twisted my toe" as a bodily change in a cause decoy, and
on one bodily decoy it listed nothing at all.

**Fresh pairs, both rules** (`results/followup/pass_rates_fresh.csv`, figure below):

| property | rule v1 | rule v2 | above cosine 0.98 |
|---|---|---|---|
| specificity | 3% | 5% | 2% |
| cause | 53% | 68% | 7% |
| timing | 18% | 92% | 72% |
| bodily | 55% | 98% | 28% |
| context | 47% | 92% | 42% |
| all 300 | **35%** (30 to 41) | **71%** (66 to 76) | **30%** (25 to 35) |

Rule v1 passed 35% of fresh pairs, against 34% in stage 1, so the stage 1 pass rate replicates.

![fresh pairs](results/followup/followup.png)

**Fresh audit, 44 pairs** (28 valid; labels and reasons in `data/followup/audit_labels_fresh.csv`):

| decision rule | accepts | precision | recall | agreement |
|---|---|---|---|---|
| rule v1 (all stage 1 checks) | 12 | 83% (55 to 95) | 36% (21 to 54) | 55% |
| rule v2 | 23 | 87% (68 to 96) | 71% (53 to 85) | 75% |
| Haiku isolation judge only | 27 | 81% (63 to 92) | 79% (61 to 90) | 75% |
| Qwen isolation judge only | 0 | n/a | 0% (0 to 12) | 36% |

**The predictions:**

- **P1 holds.** 30% of fresh decoys sat above cosine 0.98 (stage 1: 29%), 72% of timing decoys. The upper
  bound rejects minimal edits, not bad ones.
- **P2 holds.** Rule v2 recovered 36 more points of recall on the audited valid pairs (paired bootstrap 95%
  interval 18 to 54) with precision 87% against 83%. Re-weighted to all 300 pairs: recall 93% against 46%,
  precision 99% against 98%.
- **P3 holds, and it is where rule v2 breaks.** Specificity is still the lowest (5%). All three specificity
  decoys that passed rule v2 were invalid in the audit: each made the feeling weaker ("absolutely furious"
  became "upset", "completely lost" became "pretty off"). All 20 rule v2 passes for the other four properties
  were valid. The dropped sentiment gate would have caught only one of the three (VADER difference 0.40). So
  rule v2 is fine for cause, timing, bodily and context, and specificity needs its own intensity check, as
  stage 1 suggested.
- **P4 fails, clearly.** Qwen2.5-1.5B passed **0 of 800** pairs on isolation. For every kind of decoy, it said
  "yes, the emotion or its intensity differs" (median probability of Yes 0.87 to 0.93), and it said yes to
  about three properties per pair. Agreement with the Haiku isolation decision is no better than chance
  (Cohen's kappa 0.00 over 800 pairs).
- **Post-hoc, not planned** (`results/followup/posthoc_qwen.json`): to see whether Qwen was only biased
  towards "Yes" or had no signal at all, I checked how well its probability of Yes for property p separates
  decoys that targeted p from decoys that targeted something else. The AUC was 0.59 to 0.79 for Qwen, against
  0.88 to 0.98 for Haiku's yes/no flag. So there is a weak signal under a strong yes-bias. A threshold tuned to
  that signal would be fitted after the fact, so I did not use one.

What I take from it:

1. Dropping the upper similarity bound and the sentiment gate roughly doubles the usable decoys on new data
   (35% to 71%) without letting in bad cause, timing, bodily or context decoys.
2. Specificity cannot be checked by a "which properties differ" judge alone. Both Haiku and Qwen flag
   emotion or intensity on most specificity pairs, and the few that Haiku clears are still weaker. It needs a
   direct intensity comparison.
3. A judge from a different family is still the right idea, but a 1.5B model is not that judge. With its
   yes-bias it rejects everything. The next step is a mid-size open model (7 to 8B) that this 8 GB laptop
   cannot run comfortably, or a panel, checked against human labels.

### Limitations of the follow-up

- The audit is again the AI coding assistant (Claude), not a person, and the generator and the main judge are
  also Claude. That favours agreement between the Haiku judge and the audit. The 44-pair audit was done from
  the texts and target property only, but I had seen the overall pass rates (not per-pair results) before
  labelling.
- The new pairs come from the same generator and prompt as stage 1, so this tests the checker on new data, not
  on a different generator.
- Qwen got a different question format (six yes/no questions) from Haiku (one list per pair). Its failure is
  partly format and model size, not only model family.
- Everything Claude did here went through the same Claude Code account as in stage 1, which adds its own
  standing instructions to every request (see the 17 December correction above).
- Specificity has only 3 rule v2 passes in 60 decoys, so "all three were invalid" is a small number, if a
  consistent one.

## Follow-up 2, 27 December 2026: specificity at fixed intensity, and a direct intensity check

The two sections above stay as they were. This one adds new files only (`src/followup2/`,
`data/followup2/`, `results/followup2/`).

### Plan (written before any new decoy was generated or scored)

Both earlier runs found the same problem. Asked to make the feeling words vaguer, the generator also
made the feeling weaker, and the "which properties differ" judge can't separate the two. Rule v2
passed 3 specificity decoys out of 60, and all 3 were weaker rather than just vaguer. Two things to try:

1. **A generator prompt that holds intensity fixed.** It's the same 60 true descriptions as follow-up 1
   (EmpatheticDialogues test split) and the same model (Claude Haiku). Only the specificity decoy is
   rewritten, with a prompt that asks for vaguer (or more precise) feeling words *at the same strength*,
   with one example of what not to do ("absolutely furious" to "upset"). Arm O is the 60 specificity
   decoys from follow-up 1 (old prompt). Arm N is the 60 new ones. The true texts are identical, so this is a paired comparison.
2. **A direct intensity check.** A separate Claude Haiku call sees each pair and answers which text
   expresses the feeling more intensely: A, B or "same". Every pair is asked in both orders (true first,
   then decoy first) to cancel position bias. The check passes only if **both orders say "same"**.
   **Rule v3** = rule v2 + this intensity check.

So that the isolation judge sees both arms in the same way, both arms are re-judged together today,
shuffled, with the unchanged follow-up 1 prompt. Arm O's follow-up 1 isolation result is kept, and the
agreement between the two runs is reported as a test-retest figure.

**Judge from another family.** Llama-3.2-3B-Instruct (Meta, 4-bit, run locally with MLX) answers the
same intensity question as a forced choice ("1" or "2", no "same" option, both orders). From the
probability it gives each answer I get a position-averaged probability that the decoy is the weaker
text. Follow-up 1's Qwen judge failed on a yes/no format with a strong yes-bias. A forced choice
between two texts can't have that bias.

**Audit.** 40 specificity pairs, 20 drawn at random from each arm with a fixed seed, shuffled, with the arm
hidden. As before, the audit is done by the AI coding assistant (Claude), not by a person. It labels
each pair valid only if the feeling words got vaguer or more precise *and* nothing else changed,
intensity included. Labels are made from the two texts alone, before any check result for these pairs is looked at.

**False alarms.** The intensity check also runs on the 240 cause, timing, bodily and context pairs
from follow-up 1, which should keep the same intensity.

**What I expect, and what counts as failure:**

| | prediction | fails if |
|---|---|---|
| Q1 | the fixed-intensity prompt makes usable specificity decoys | the arm N pass rate under rule v3 is not at least 20 points above arm O (same 60 true texts) |
| Q2 | rule v3 lets in no more bad specificity decoys | rule v3 precision on the 40 audited pairs is below 80%, or it accepts fewer than 5 of them (too few to tell) |
| Q3 | the intensity check doesn't reject good decoys of other kinds | it fails more than 15% of the non-specificity pairs that passed rule v2 in follow-up 1 |
| Q4 | the Haiku intensity judge is stable under order swap | the two orders give the same answer on fewer than 80% of the 360 pairs |
| Q5 | a 3B judge from another family sees the same intensity drops | its decoy-is-weaker probability separates pairs Haiku calls weaker in both orders from pairs Haiku calls the same in both, with an AUC below 0.75 (120 specificity pairs) |

Intervals are 95% Wilson intervals, and a paired bootstrap over the 60 true texts is used for the Q1 gap. Results
go below this plan, failures included.

### Results (run 27 December 2026, 02:50 to 03:30 UK)

**Four of the five predictions failed, and the fifth passed only on a sample too lopsided to count.**
Rule v3 accepted no specificity decoys from either arm. The intensity check, as I designed it, can't be used as a gate.
What did come out is a clearer picture of where the problem sits: the generator, the "same intensity" judge and the
isolation judge each fail in their own way (`results/followup2/summary.json`).

**Specificity decoys, same 60 true texts** (`results/followup2/spec_pass_rates.csv`):

| | old prompt (arm O) | fixed-intensity prompt (arm N) |
|---|---|---|
| length within 10% | 87% | 100% |
| isolation judge lists only "specificity" | 5% | 2% |
| rule v2 | 3% | 2% |
| Haiku: decoy **weaker** in both orders | **88%** (78 to 94) | **32%** (21 to 44) |
| Haiku: decoy **stronger** in both orders | 3% | **28%** (19 to 41) |
| Haiku: **same** in both orders | 0% | 5% |
| rule v3 | 0% | 0% |
| valid in the blind audit (20 per arm) | **0 of 20** (0 to 16) | **4 of 20** (8 to 42) |

![follow-up 2](results/followup2/followup2.png)

**The predictions:**

- **Q1 fails.** Rule v3 passed 0 of 60 in both arms, a gap of 0 points against the 20 I asked for. The prompt did
  change something, though. Haiku called 88% of the old-prompt decoys weaker than the original, and 32% of the new
  ones. But 28% of the new ones now read *stronger*. Told to keep the feeling as strong, the generator overshot
  ("rush of warmth" became "overwhelming warmth"), or swapped in synonyms without making anything vaguer
  ("absolute certainty" became "total conviction"). The isolation judge noticed the second problem: for 45 of the
  60 new decoys it didn't list specificity at all.
- **Q2 fails.** Rule v3 accepted none of the 40 audited pairs, so there's no precision to report. The audit found 4
  valid decoys, all in arm N ("a bundle of nerves, terrified" became "extremely anxious, very afraid"). Rule v2
  accepted 2 of the 40, and 1 of them was valid. So the new prompt makes a few usable specificity decoys (4 of 20
  against 0 of 20 in the audit), but none of the automatic checks here can pick them out.
- **Q3 fails badly.** The intensity check failed **74%** (68 to 79) of the cause, timing, bodily and context
  decoys that had passed rule v2, against the 15% I allowed: 90% of bodily, 82% of timing, 73% of cause and 49%
  of context. With "same" as an option, Haiku still finds an intensity difference in almost every pair, even
  when only the setting changed. Requiring "same" in both orders therefore rejects nearly everything.
- **Q4 fails.** The two orders gave the same answer on 64% of the 360 pairs (58 to 68; Cohen's kappa 0.45),
  against the 80% I asked for. A third of the judgements flip when the texts swap places.
- **Q5 passes on paper only.** The Llama decoy-is-weaker probability separated "Haiku says weaker" from "Haiku
  says same" with an AUC of 0.90, but Haiku said "same" in both orders for only 3 of the 120 specificity pairs. An
  AUC on 72 against 3 pairs tells me very little, so I don't count this as a pass.

**Post-hoc, not planned** (`results/followup2/posthoc.json`). To see whether Llama carries any real signal, I
used all 360 pairs instead of only specificity. Its position-averaged probability separates Haiku's "weaker in both
orders" (107 pairs) from "same in both" (67) with an AUC of 0.83, and from "stronger in both" (55) with 0.92.
Its probability is highest for the old-prompt specificity decoys (mean 0.62) and sits near 0.50 for every other
group. On its own it is badly order-biased: it picks the first text in 96% of the 720 prompts, so a single order
is useless and only the averaged score carries the signal. Against the 40 audit labels its AUC is 0.69.
So, unlike the 1.5B Qwen yes/no judge in follow-up 1, a 3B model from a different family asked for a forced choice
between two texts does pick up intensity drops. It is the first cross-family signal in this project, but it comes
from an analysis I chose after the planned test fell through.

**A side result on the isolation judge.** I re-ran it on the 60 old-prompt specificity pairs with the unchanged
prompt. It passed 4 of them on 21 December and 3 today, and **none of them was the same pair** (kappa −0.06).
Its few specificity passes are noise.

What I take from it:

1. Prompting alone does not hold intensity fixed. It turns a one-way problem (always weaker) into a two-way one
   (weaker or stronger). Usable specificity decoys probably need a generate-and-filter loop: many candidates per
   text, scored on intensity, keeping the one nearest the original.
2. Asking a judge "A, B or the same?" is the wrong instrument for intensity: the judge rarely says "same", and the
   answer depends on the order. A graded comparison is better: a forced choice in both orders, averaged, then a
   tolerance band set on pairs that should not differ (cause, timing, bodily, context).
3. A human comparison is the measure I'd trust most. The audit here is still the AI coding assistant, and the
   4 valid decoys I found are all borderline calls.

### Limitations of follow-up 2

- The audit is the AI coding assistant (Claude) again, not a person. It labelled the 40 pairs blind to the arm and
  to every check result, but it is the same model family as the generator and both Haiku judges. Three of its four
  "valid" calls are marked borderline in `data/followup2/audit_labels_spec.csv`.
- 40 audited pairs and 4 valid ones give wide intervals: 0 to 16% against 8 to 42% for the two arms.
- The intensity judge saw pairs in batches of 20 drawn from all five properties. Some of its tendency to find
  differences may come from the batch format, not just the question.
- Llama-3.2-3B ran at 4-bit on an 8 GB laptop with memory swap. A larger or full-precision model may behave
  differently.
- Everything Claude did here went through the same Claude Code account as before, which adds its own standing
  instructions to every request (see the 17 December correction).

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pandas textstat vaderSentiment sentence-transformers matplotlib
mkdir -p raw/ed && curl -L https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz | tar -xz -C raw/ed
.venv/bin/python src/generate.py 100     # needs the Claude Code CLI (claude -p --model haiku)
.venv/bin/python src/check.py
.venv/bin/python src/report.py
```

Follow-up (needs `mlx-lm` and `scikit-learn` too, and an Apple-silicon Mac for MLX):

```bash
.venv/bin/python src/followup/generate_fresh.py                    # 60 test-split situations, Claude Haiku
.venv/bin/python src/followup/check_fresh.py                       # rule v1 + v2, Haiku isolation judge
.venv/bin/python src/followup/judge_open.py data/pairs_checked.jsonl data/followup/qwen_stage1.jsonl
.venv/bin/python src/followup/judge_open.py data/followup/pairs_fresh_checked.jsonl data/followup/qwen_fresh.jsonl
.venv/bin/python src/followup/audit_sample_fresh.py                # prints the audit sample, texts only
.venv/bin/python src/followup/report_followup.py
.venv/bin/python src/followup/posthoc_qwen.py
```

Follow-up 2 (same venv plus `mlx-lm`; uses the cached follow-up 1 data, so no dataset download):

```bash
.venv/bin/python src/followup2/generate_spec.py      # 60 fixed-intensity specificity decoys, Claude Haiku
.venv/bin/python src/followup2/audit_sample_spec.py  # blind audit sample (texts only); key kept apart
.venv/bin/python src/followup2/check_spec.py         # rule v2, isolation re-judge, two-order intensity judge
.venv/bin/python src/followup2/judge_llama.py        # Llama-3.2-3B-Instruct-4bit forced-choice intensity
.venv/bin/python src/followup2/report_spec.py
```

`data/descriptions.jsonl` and `data/pairs_checked.jsonl` hold every generated text and every
check result, so the report can be re-run without new API calls.

## Licence

MIT for the code. EmpatheticDialogues is CC BY-NC 4.0. The generated descriptions here are
paraphrases written by a model from its situation prompts, shared for research use under the
same non-commercial terms.
