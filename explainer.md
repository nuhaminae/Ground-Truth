# Explainer: What DPO Changed That Prompting Alone Did Not

*Context: Week 11 Tenacious-Bench. A prompt-engineered judge had the full evaluation
rubric in context but was too conservative — it correctly rejected all bad outputs but
also rejected several good ones (76.92% strict pairwise accuracy). After DPO training on
65 preference pairs, accuracy jumped to 96.15%. The question is: mechanistically, what
did DPO change?*

---

## The Core Difference: Context vs Weights

**Prompting** puts the rules in the model's context window at inference time. The model
reads the rubric, reasons over it, and generates a verdict. The base model's internal
decision boundary — what it considers "acceptable" vs "bad" — is unchanged. All the
evaluation logic lives in the prompt, not in the model.

The problem: the base model's prior about what constitutes a safe, acceptable output
tends to be cautious. When you give it a strict rubric, it compounds that caution.
The result is a judge that rejects bad outputs correctly but also over-rejects borderline
good ones — exactly the conservatism you observed.

**DPO** writes the preference signal directly into the model's adapter weights. The base
model is no longer just reading a rubric at inference time; it has been updated to
internalize the distinction between your `chosen` (acceptable) and `rejected` (bad)
examples. The decision boundary moves.

---

## How DPO Builds the Training Signal

DPO uses the following loss:

```
loss = -log σ( β × [ log π(chosen|prompt) - log π_ref(chosen|prompt)
                    - log π(rejected|prompt) + log π_ref(rejected|prompt) ] )
```

Breaking this down:

- `π` is the model being trained (your fine-tuned judge)
- `π_ref` is the frozen reference model (the base model before DPO)
- `β` controls how far the trained policy is allowed to drift from the reference
- The bracketed term is the **log-prob margin**: how much more the trained model favors
  `chosen` over `rejected` relative to what the reference model already preferred

The reference model acts as a regularizer. It prevents the model from collapsing onto
the 65 training pairs and destroying everything it already knows. The training signal is
not "be more confident in general" — it is "shift your preference specifically toward
`chosen` over `rejected`, relative to where you started."

This is what prompting cannot do. Prompting can tell the model what the rules are.
DPO tells the model, at the weight level, which side of the boundary these specific
examples fall on.

---

## Why 65 Pairs Can Still Shift Behavior

65 pairs is a small dataset, but DPO does not need many examples to move a decision
boundary if the base model is already close. The base model already has general language
understanding and some sense of quality. DPO's role is to **calibrate** that existing
capability to your specific rubric — not to teach the model language from scratch.

Think of it as: the prompted judge knew the rules but applied them with the wrong
threshold. DPO shifted the threshold by showing the model 65 examples of where the line
actually sits in your benchmark. This is threshold calibration via preference learning,
and it is highly efficient when the base model is capable.

The risk is the flip side: with only 65 pairs, what looks like generalization might be
the model recognizing stylistic patterns in your benchmark (sentence structure, phrasing
of acceptable vs bad outputs) rather than internalizing the underlying judgment principle.
That is the overfitting hypothesis.

---

## Four Hypotheses for the Improvement

### 1. Preference learning — new Tenacious-specific judgment
The model genuinely learned the evaluation criteria for your benchmark. It now reasons
about outputs differently because the weights encode the distinction between acceptable
and bad in the Tenacious-Bench domain.

**Evidence for:** Accuracy holds on held-out pairs not seen during training.
**Evidence against:** Accuracy collapses on held-out pairs or on a second benchmark.

### 2. Decision boundary shift
The base model's boundary was already in roughly the right place, but too conservative.
DPO nudged the boundary toward accepting more borderline-acceptable outputs without
degrading rejection of bad ones.

**Evidence for:** False negative rate (good outputs rejected) drops sharply; true
negative rate (bad outputs rejected) stays high.
**Evidence against:** Both rates change proportionally — the whole boundary moved, not
just the conservative end.

### 3. Calibration improvement
The prompted judge produced outputs where the model's internal confidence in "acceptable"
vs "bad" was poorly separated. DPO widened the margin between the two classes, making
the judge more decisive and less sensitive to prompt wording.

**Evidence for:** Reward margin (`chosen − rejected` log-prob) is wider on the DPO
model than on the prompted judge evaluated against the same pairs.
**Evidence against:** Margins are similar; the improvement comes from something else.

### 4. Overfitting / style memorization
With 65 pairs, the model may have learned surface patterns from the training examples
rather than the underlying principle. It recognizes the style of your benchmark's
"acceptable" outputs and matches on that, not on rubric compliance.

**Evidence for:** Accuracy is high on training-distribution pairs but drops on examples
with different phrasing or from a different source mode.
**Evidence against:** Per-source-mode accuracy is consistent; failed-pair inspection
shows no obvious stylistic clustering.

---

## Diagnostic Plan

Run these to distinguish the four hypotheses:

| Diagnostic | What it rules in/out |
|---|---|
| **Train vs dev reward margins** | If train margins >> dev margins, overfitting is likely |
| **Held-out margin distribution** | Wide, well-separated margins → calibration improved; narrow → brittle boundary |
| **Per-source-mode accuracy** | Consistent across modes → genuine preference learning; drops on unseen modes → style memorization |
| **Failed-pair inspection** | Cluster the remaining errors by type and phrasing to detect stylistic bias |
| **Threshold sweep** | Vary the acceptance threshold; if a small shift recovers accuracy, the boundary moved but calibration is still coarse |
| **Prompted judge on same base model** | Control for model capability: run the same rubric prompt on the base model used for DPO. If the gap shrinks, DPO's contribution is confirmed as weight-level preference learning, not just a better base model |

---

## The Most Likely Explanation

Given the jump from 76.92% to 96.15% on only 65 pairs, the most likely cause is a
combination of **decision boundary shift** and **calibration improvement** — not
overfitting and not fully new judgment. The prompted judge already had the rules; it
was applying them with the wrong threshold and too much caution. DPO gave the model 65
labeled examples of where the line actually sits, and the base model's capability was
sufficient to generalize from that.

The overfitting risk is real but secondary — check held-out margins and per-source-mode
accuracy to confirm the improvement transfers beyond the training distribution.

---

## Artifacts This Informs

- [src/training/train_judge.py](src/training/train_judge.py) — DPO training config, β value, reference model setup
- [configs/training_config.yaml](configs/training_config.yaml) — hyperparameters for the 65-pair run
- [src/evaluation/eval_judge.py](src/evaluation/eval_judge.py) — reward margin computation, held-out eval
- [src/evaluation/eval_prompted_judge.py](src/evaluation/eval_prompted_judge.py) — baseline for same-base-model comparison
- [models/model_card.md](models/model_card.md) — document what DPO changed and the diagnostic findings
- [reports/final_report_v2.md](reports/final_report_v2.md) — full interpretation of the 76.92% → 96.15% result
