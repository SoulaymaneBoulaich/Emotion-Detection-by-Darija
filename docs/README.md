# Work Completed: Darija Emotion Baselines

The five-model final comparative evaluation and its reproducible audit are
documented in the [team evaluation results](team_evaluation_results.md).

This document summarizes the implementation and experiments completed for the
multi-label Moroccan Darija emotion-classification task. It records the work
and observed results; it does not claim instructor review or set the project's
public status.

The submitted Colab notebook and its separate result bundle are documented in
the [final evaluation report](tasnim_final_evaluation.md). They are preserved
under `notebooks/` and `outputs/colab_baselines/` without replacing the earlier
local results under `outputs/baselines/`.

## Implementation

- Added a character 2-5-gram TF-IDF and one-vs-rest logistic-regression
  baseline, plus an independent per-label majority-class baseline.
- Implemented a scratch PyTorch BiLSTM with a training-only vocabulary,
  128-dimensional embeddings, 128 hidden units per direction, dropout, and a
  multi-label output layer.
- Added per-emotion precision, recall, and F1, target macro-F1, all-label
  micro-F1, and mean/sample-standard-deviation aggregation across seed runs.
- Built an experiment runner that trains the BiLSTM with seeds 42, 43, and 44,
  selects each seed's checkpoint using development target macro-F1, evaluates
  on the fixed test split at a 0.5 threshold, and saves results.
- Added charts for per-emotion F1, training curves, label co-occurrence, and
  the confusion matrix on single-emotion gold examples.
- Added grouped review of misclassified examples and Captum Integrated
  Gradients token attributions for a reproducible sample of errors.
- Added focused tests, dependency declarations, and usage instructions.

## Experiment run and results

The completed run used the official `ary` train/dev/test splits (1,608 / 267 /
812 examples), trained the BiLSTM for 10 epochs per seed, and used CPU in the
recorded local run.

| Model | Target macro-F1 | All-label micro-F1 |
|---|---:|---:|
| Character TF-IDF + logistic regression | 0.485 | 0.450 |
| Per-label majority | 0.000 | 0.000 |
| Scratch BiLSTM (3 seeds) | 0.244 ± 0.058 | 0.282 ± 0.023 |

The TF-IDF baseline was strongest in this experiment. The majority baseline
predicts zero for all labels because all label-positive rates are below 50%.
The BiLSTM shows lower scores and variation by seed. The full per-emotion
metrics, seed scores, and interpretation are in the
[baseline results report](baseline_results.md).

## Error review and attribution

The best-development-seed BiLSTM run had 644 test examples with at least one
incorrect label. The heuristic groups were: 523 general/manual review, 89
multiple-gold-label cases, 21 repeated-letter elongation cases, 6 Arabic/Latin
code-switching cases, and 5 possible sarcasm-marker cases. These are review
prompts rather than human-confirmed causes.

Integrated Gradients was run on 10 sampled BiLSTM errors, using a zero
embedding baseline and 32 integration steps. Attributions are diagnostic
clues, not causal explanations.

## Generated evidence

The experiment outputs are under [`outputs/baselines/`](../outputs/baselines/):

- [Metrics, seed aggregates, and attributions](../outputs/baselines/metrics.json)
- [Training histories](../outputs/baselines/training_history.json)
- [Test predictions](../outputs/baselines/test_predictions.csv)
- [Editable BiLSTM error review](../outputs/baselines/bilstm_errors.csv)
- [Grouped error examples](../outputs/baselines/error_groups.json)
- [Per-emotion F1 chart](../outputs/baselines/per_emotion_f1.png)
- [Training curves](../outputs/baselines/training_curves.png)
- [Label co-occurrence chart](../outputs/baselines/label_cooccurrence.png)
- [Single-emotion confusion matrix](../outputs/baselines/single_emotion_confusion.png)

The initial baseline-only test run completed with 122 passing tests and one
pre-existing scheduler-order warning. The current integration adds a focused
attribution test; see the [final evaluation report](tasnim_final_evaluation.md)
for the updated full-suite result.
