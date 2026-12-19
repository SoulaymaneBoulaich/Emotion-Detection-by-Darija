# TF-IDF and BiLSTM baseline results

## Status and scope

These are local results for the official BRIGHTER Moroccan Arabic (`ary`)
splits: 1,608 train, 267 dev, and 812 test texts. The task predicts six
independent labels: anger, disgust, fear, joy, sadness, and surprise. The
primary macro-F1 averages anger, fear, joy, and sadness; micro-F1 uses all six
labels. This report is project evidence for instructor review, not a public
status announcement.

The character TF-IDF/logistic-regression and per-label majority baselines were
run once because they are deterministic with the selected settings; their
reported standard deviations are zero. The scratch BiLSTM was trained with
seeds 42, 43, and 44 for 10 epochs, using the best development target macro-F1
checkpoint from each run. Its test predictions use a 0.5 threshold. BiLSTM
seed aggregates use sample standard deviation (`ddof=1`).

## Summary

| Model | Target macro-F1 | All-label micro-F1 | Runs |
|---|---:|---:|---:|
| Character TF-IDF + logistic regression | 0.485 ± 0.000 | 0.450 ± 0.000 | 1 deterministic run |
| Per-label majority | 0.000 ± 0.000 | 0.000 ± 0.000 | 1 deterministic run |
| Scratch BiLSTM | 0.244 ± 0.058 | 0.282 ± 0.023 | 3 seeds |

The majority baseline predicts zero for every label because every positive
label is below 50% prevalence in train. The TF-IDF baseline is strongest in
this run. The BiLSTM's results are substantially lower and variable by seed;
this is useful evidence that the scratch model needs further tuning and is
not yet a competitive replacement for TF-IDF.

| Seed | Best epoch | Dev target macro-F1 | Test target macro-F1 | Test micro-F1 |
|---:|---:|---:|---:|---:|
| 42 | 10 | 0.286 | 0.299 | 0.303 |
| 43 | 9 | 0.195 | 0.182 | 0.257 |
| 44 | 7 | 0.260 | 0.252 | 0.285 |

Seed 42 had the highest development macro-F1 and supplies the single-seed
predictions used for the displayed co-occurrence chart, confusion matrix, and
error review.

## Per-emotion test metrics

Each cell is precision / recall / F1. BiLSTM cells show mean ± sample standard
deviation across seeds; deterministic baselines show their single-run value.

| Emotion | TF-IDF P / R / F1 | Majority P / R / F1 | BiLSTM P / R / F1 |
|---|---|---|---|
| anger | 0.476 / 0.472 / 0.474 | 0 / 0 / 0 | 0.321 ± 0.013 / 0.423 ± 0.231 / 0.345 ± 0.089 |
| disgust | 0.278 / 0.128 / 0.175 | 0 / 0 / 0 | 0.033 ± 0.058 / 0.026 ± 0.044 / 0.029 ± 0.050 |
| fear | 0.455 / 0.397 / 0.424 | 0 / 0 / 0 | 0.083 ± 0.072 / 0.116 ± 0.175 / 0.077 ± 0.092 |
| joy | 0.476 / 0.533 / 0.503 | 0 / 0 / 0 | 0.393 ± 0.129 / 0.386 ± 0.391 / 0.285 ± 0.093 |
| sadness | 0.564 / 0.516 / 0.539 | 0 / 0 / 0 | 0.353 ± 0.131 / 0.349 ± 0.256 / 0.271 ± 0.153 |
| surprise | 0.316 / 0.380 / 0.345 | 0 / 0 / 0 | 0.300 ± 0.087 / 0.059 ± 0.059 / 0.088 ± 0.075 |

## Charts and analysis artifacts

- [Per-emotion F1 comparison](../outputs/baselines/per_emotion_f1.png)
- [BiLSTM training curves](../outputs/baselines/training_curves.png)
- [Gold and predicted label co-occurrence](../outputs/baselines/label_cooccurrence.png)
- [Confusion matrix on single-emotion gold texts](../outputs/baselines/single_emotion_confusion.png)
- [Complete metrics, seed scores, and token attributions](../outputs/baselines/metrics.json)
- [Grouped error examples](../outputs/baselines/error_groups.json)
- [Editable error review table](../outputs/baselines/bilstm_errors.csv)
- [Test predictions](../outputs/baselines/test_predictions.csv)

The selected BiLSTM seed produced 644 test texts with at least one label
mismatch. The cause groups are heuristic review prompts, not confirmed
annotations: 523 other / needs manual review, 89 with multiple gold labels,
21 with repeated-letter elongation, 6 containing both Arabic and Latin
scripts, and 5 matching an explicit sarcasm marker. The heuristics use
token-bounded sarcasm markers and ignore repeated punctuation when tagging
spelling variation. Counts can overlap conceptually, but each example is
assigned one group by the fixed precedence in the analysis function.

Integrated Gradients were computed for 10 reproducibly sampled BiLSTM errors,
targeting the first false-negative label (or first false-positive label when
there is no false negative). Attribution is over the model's sigmoid output,
using zero embedding vectors as the baseline and 32 integration steps. The
sample includes informative lexical tokens, but also punctuation, years, and
placeholder tokens; these explanations should therefore be treated as
diagnostic clues, not causal evidence about human emotion.

## Reproducibility and limitations

Run the experiment from the repository root with:

```powershell
python -m src.models.baselines.run_experiments --seeds 42 43 44 --epochs 10
```

The runner writes the raw seed records, aggregates, predictions, charts,
error groups, and attributions under `outputs/baselines/`. Test results are
reported at the fixed 0.5 threshold; no test-driven threshold tuning was
performed. The three seeds are repeated runs on the same fixed data split,
not independent test datasets. Cause categories are approximate heuristics
and should be manually checked before being quoted as findings.
