# Tasnim's Final Colab Evaluation

This report documents the submitted Colab notebook and its result archive. The
archive is kept separately from the earlier local run; no frozen DarijaBERT
model was retrained, and the original baseline results were not overwritten.
DarijaBERT remains a provisional comparison pending verification of matching
evaluation data and methodology.

## Colab baseline results

The supplied run used the official Moroccan Arabic (`ary`) splits and BiLSTM
seeds 42, 43, and 44. The test split contains 812 examples. Target macro-F1
averages anger, fear, joy, and sadness; micro-F1 includes all six labels.
BiLSTM values are means and sample standard deviations across seeds
(`ddof=1`); the deterministic baselines were run once.

The notebook records an initial Captum failure followed by a successful
rerun after globally disabling cuDNN. Therefore, the archived BiLSTM outputs
may reflect training without cuDNN acceleration. They are retained as
submitted and were not regenerated, in accordance with the instruction not to
retrain completed experiments.

| Model | Target macro-F1 | All-label micro-F1 |
|---|---:|---:|
| Character TF-IDF + logistic regression | 0.4849 ± 0.0000 | 0.4496 ± 0.0000 |
| Per-label majority | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Scratch BiLSTM (3 seeds) | 0.2612 ± 0.0509 | 0.2850 ± 0.0124 |
| DarijaBERT (reported reference; provisional) | 0.5638 ± 0.0137 | 0.5384 ± 0.0188 |

The TF-IDF and majority values are consistent with the earlier baseline
results. The Colab BiLSTM aggregate differs from the earlier local run and is
reported as a separate experiment, not as a replacement. Per-emotion metrics
and individual seed records are in
[`metrics.json`](../outputs/colab_baselines/metrics.json).

| Emotion | TF-IDF F1 | Majority F1 | BiLSTM F1 (mean ± sample SD) |
|---|---:|---:|---:|
| Anger | 0.4740 | 0.0000 | 0.3542 ± 0.0186 |
| Disgust | 0.1754 | 0.0000 | 0.0180 ± 0.0312 |
| Fear | 0.4237 | 0.0000 | 0.0823 ± 0.1187 |
| Joy | 0.5031 | 0.0000 | 0.3412 ± 0.0912 |
| Sadness | 0.5388 | 0.0000 | 0.2672 ± 0.1347 |
| Surprise | 0.3451 | 0.0000 | 0.0913 ± 0.0818 |

### Provisional DarijaBERT comparison

The notebook adds DarijaBERT values described there as Soulaymane's documented
results. It converts the quoted population standard deviations to sample
standard deviations for the table above. The corresponding metrics were not
recomputed from DarijaBERT checkpoints or prediction files in this task.
Before treating this as an apples-to-apples comparison, verify that both
systems use the same test examples, label subset, macro-F1 definition,
thresholding, and seed-aggregation procedure. The comparison is descriptive
and provisional; no DarijaBERT source code or model artifacts were changed.

## Error review and attribution

The selected BiLSTM run has 653 test examples with one or more label
mismatches. The automated cause groups are heuristic review aids, not
validated labels:

| Heuristic group | Examples |
|---|---:|
| Other / needs manual review | 530 |
| Multiple gold labels | 87 |
| Spelling variation | 23 |
| Code-switching | 8 |
| Possible sarcasm | 5 |

The supplied [`manual_error_review.csv`](../outputs/colab_baselines/manual_error_review.csv)
contains 30 proposed cause labels and justifications. They are preserved as
proposed annotations only; a human reviewer must validate them before they are
reported as confirmed error causes or used as ground truth.

Integrated Gradients was run for 10 sampled errors with Captum. The saved
token attributions and example images are diagnostic evidence, not causal
explanations. The attribution helper now disables cuDNN only inside the
Integrated Gradients call to avoid the eval-mode RNN backward incompatibility.
With this fix, future training can retain normal GPU/cuDNN acceleration. A
focused test verifies the flag is disabled during Captum and restored
afterward. CUDA was unavailable in the integration environment, so the actual
GPU/cuDNN path still needs a Colab smoke test. The notebook's global cuDNN
toggle was removed; the notebook and archived results were not executed or
regenerated during integration.

## Preserved files

- [Completed Colab notebook](../notebooks/detectionemotion.ipynb)
- [Colab result bundle](../outputs/colab_baselines/)
- [Model comparison CSV](../outputs/colab_baselines/model_comparison.csv)
- [Training curves](../outputs/colab_baselines/training_curves.png)
- [Per-emotion F1 chart](../outputs/colab_baselines/per_emotion_f1.png)
- [Label co-occurrence chart](../outputs/colab_baselines/label_cooccurrence.png)
- [Single-emotion confusion matrix](../outputs/colab_baselines/single_emotion_confusion.png)
- [Grouped errors](../outputs/colab_baselines/error_groups.json)
- [Test predictions](../outputs/colab_baselines/test_predictions.csv)
- [Training history](../outputs/colab_baselines/training_history.json)

The notebook records a Colab test run of 122 passing tests with one
pre-existing scheduler-order warning. The current integration test run passed
all 123 tests and reported the same pre-existing scheduler-order warning.
