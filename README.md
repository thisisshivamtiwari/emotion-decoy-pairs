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

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pandas textstat vaderSentiment sentence-transformers matplotlib
mkdir -p raw/ed && curl -L https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz | tar -xz -C raw/ed
.venv/bin/python src/generate.py 100     # needs the Claude Code CLI (claude -p --model haiku)
.venv/bin/python src/check.py
.venv/bin/python src/report.py
```

`data/descriptions.jsonl` and `data/pairs_checked.jsonl` hold every generated text and every
check result, so the report can be re-run without new API calls.

## Licence

MIT for the code. EmpatheticDialogues is CC BY-NC 4.0. The generated descriptions here are
paraphrases written by a model from its situation prompts, shared for research use under the
same non-commercial terms.
