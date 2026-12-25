# Final team evaluation: Moroccan Darija emotion detection

## Scope and reproducibility

This report compares the five submitted systems on the 812-example BRIGHTER
Moroccan Arabic (`ary`) test split: Majority, TF-IDF + Logistic Regression,
BiLSTM, DarijaBERT, and XLM-RoBERTa. It uses saved prediction and metric
artifacts only; it does not retrain models, change frozen experiments, or load
checkpoints.

From the repository root, reproduce and audit the comparison with:

```powershell
python -m src.evaluation.team_comparison
```

The read-only script aligns sample IDs and gold labels to
[`data/raw/ary/test.csv`](../data/raw/ary/test.csv), recomputes available
prediction metrics, verifies the saved transformer probabilities against each
seed's saved thresholds, cross-checks seed metric files, and validates all
four supplied comparison tables in [`outputs/team_evaluation/`](../outputs/team_evaluation/).
It fails on missing, misaligned, or inconsistent evidence. For BiLSTM, only
the selected seed's row-level predictions are archived; the three-seed
aggregate is therefore checked against the saved seed-level metrics rather
than reconstructed from three prediction files.

The target macro-F1 is the unweighted mean of anger, fear, joy, and sadness
F1. Micro-F1 pools decisions across all six labels. Exact match requires all
six predictions for an example to match; Hamming loss is the fraction of
individual label decisions that are incorrect. “Errors” counts examples with
at least one incorrect label, and error rate is `1 - exact match`.

For three-seed results, this report uses the **sample standard deviation**
(`ddof=1`) calculated from seed-level scores; a single deterministic run has
SD 0. The DarijaBERT and XLM-R archived aggregate JSON/summary artifacts also
report population SD (`ddof=0`). Those population SDs are not the values in
the final comparison table; the audit recomputes sample SD consistently from
the saved per-seed metrics. Seed variation on one shared test split is
descriptive and is not uncertainty across independent test samples.

## Overall results

Scores are fractions on the 0–1 scale. Neural model cells are mean ± sample
SD across seeds 42, 43, and 44; Majority and TF-IDF are single saved runs.

| Model | Target macro-F1 | All-label micro-F1 |
|---|---:|---:|
| DarijaBERT | 0.5638 ± 0.0137 | 0.5384 ± 0.0188 |
| XLM-RoBERTa | 0.5490 ± 0.0132 | 0.5174 ± 0.0111 |
| TF-IDF + Logistic Regression | 0.4849 ± 0.0000 | 0.4496 ± 0.0000 |
| BiLSTM (three-seed mean) | 0.2612 ± 0.0509 | 0.2850 ± 0.0124 |
| Majority | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

### BiLSTM selected run versus seed average

The saved single-run BiLSTM predictions are from **seed 42**, selected because
it had the highest development target macro-F1 (0.3033) among seeds 42, 43,
and 44. Its test target macro-F1 is **0.3179**, micro-F1 **0.2952**, exact
match **0.1958**, Hamming loss **0.2557**, and 653 examples have at least one
label error. These are selected-seed metrics, not the three-seed mean.

The overall table instead reports the mean and sample SD over all three
BiLSTM seed metrics: target macro-F1 **0.2612 ± 0.0509**, micro-F1
**0.2850 ± 0.0124**. The per-emotion table below likewise shows three-seed
BiLSTM means and sample SDs. The selected seed's error count is used in the
error table because only that seed's row-level BiLSTM predictions are
archived; it must not be interpreted as a three-seed average.

## Per-emotion F1

Cells show F1 mean ± sample SD across seeds; the deterministic baselines have
one run and SD 0. BiLSTM values are the three-seed mean, not seed 42 alone.

| Emotion | Majority | TF-IDF + LR | BiLSTM | DarijaBERT | XLM-RoBERTa |
|---|---:|---:|---:|---:|---:|
| Anger | 0.0000 ± 0.0000 | 0.4740 ± 0.0000 | 0.3542 ± 0.0186 | 0.5834 ± 0.0267 | 0.5443 ± 0.0305 |
| Disgust | 0.0000 ± 0.0000 | 0.1754 ± 0.0000 | 0.0180 ± 0.0312 | 0.3445 ± 0.0316 | 0.3370 ± 0.0962 |
| Fear | 0.0000 ± 0.0000 | 0.4237 ± 0.0000 | 0.0823 ± 0.1187 | 0.4154 ± 0.0125 | 0.4193 ± 0.0210 |
| Joy | 0.0000 ± 0.0000 | 0.5031 ± 0.0000 | 0.3412 ± 0.0912 | 0.6760 ± 0.0009 | 0.6353 ± 0.0351 |
| Sadness | 0.0000 ± 0.0000 | 0.5388 ± 0.0000 | 0.2672 ± 0.1347 | 0.5805 ± 0.0196 | 0.5973 ± 0.0346 |
| Surprise | 0.0000 ± 0.0000 | 0.3451 ± 0.0000 | 0.0913 ± 0.0818 | 0.4548 ± 0.0463 | 0.3684 ± 0.0616 |

## Errors and label-wise disagreement

Error counts and rates use the exact scope of the archived comparison:
DarijaBERT and XLM-R counts/rates average their three seed-level values;
Majority and TF-IDF are single runs; BiLSTM uses the selected seed 42.
Exact-match and Hamming values for the three-seed systems are seed means.

| Model | Examples with ≥1 error | Exact match | Hamming loss | Example error rate |
|---|---:|---:|---:|---:|
| DarijaBERT (three-seed mean) | 471.7 | 0.4191 | 0.1440 | 58.09% |
| XLM-RoBERTa (three-seed mean) | 483.0 | 0.4052 | 0.1526 | 59.48% |
| TF-IDF + Logistic Regression | 517 | 0.3633 | 0.1593 | 63.67% |
| BiLSTM (selected seed 42) | 653 | 0.1958 | 0.2557 | 80.42% |
| Majority | 585 | 0.2796 | 0.1445 | 72.04% |

Majority has zero F1 because the saved baseline predicts no positive labels,
yet its Hamming loss is lower than TF-IDF's: most individual label positions
are negative. Its example-wise exact match is lower because any omitted
positive emotion makes an example incorrect. This illustrates why the
multilabel scores should be interpreted together rather than treating
Hamming loss as a substitute for F1 or exact match.

## Evaluation and threshold protocols

- **Majority:** one deterministic, per-label majority-class run. The saved
  baseline predicts all zeros because every training-label prevalence is
  below 50%.
- **TF-IDF + Logistic Regression:** one deterministic character TF-IDF /
  one-vs-rest logistic-regression run with a 0.5 probability cutoff.
- **BiLSTM:** three saved training seeds; each seed's checkpoint was selected
  on development target macro-F1. Test predictions use a fixed 0.5 cutoff.
  The archived row-level file contains the development-selected seed 42.
- **DarijaBERT:** three seed-specific runs with per-label thresholds tuned on
  development predictions and then frozen for that seed's test prediction.
- **XLM-RoBERTa:** three seed-specific runs with per-label development-tuned
  thresholds. Its archived original search procedure also computed
  fixed-threshold test scores during search and before final threshold
  tuning—a documented protocol deviation. The reported final predictions
  use the saved development-tuned thresholds; the earlier test access remains
  a limitation when interpreting the result.

The comparison therefore evaluates **complete saved systems**, not an
architecture-only experiment under one common decision rule. In particular,
the fixed 0.5 baseline decisions and the neural models' per-label tuned
thresholds can affect both ranking and error profiles.

## Scientific interpretation

DarijaBERT has the highest saved three-seed target macro-F1, 1.48 percentage
points above XLM-RoBERTa; the gap is descriptive and does not establish
statistical significance. XLM-RoBERTa exceeds TF-IDF by 6.41 percentage
points in target macro-F1 and has a substantial advantage on disgust. TF-IDF
slightly exceeds both transformer means on fear F1. DarijaBERT's strongest
emotion is joy, while the BiLSTM remains below TF-IDF on the overall target
macro-F1 mean and shows considerable seed variation, especially on fear and
sadness.

Disgust is a particularly fragile comparison: the test split has only 39
positive examples, and the development split has 11. Per-emotion differences
and seed variation should therefore be treated cautiously. Three seeds on
the same split do not support claims of broad generalization or significance.

## Scope exclusions and limitations

- The external DarijaBERT evaluation is **separate**. It uses a different
  external dataset and label mapping; its external examples and metrics are
  not pooled with these 812 BRIGHTER test examples.
- The raw-versus-normalized experiment is **unverified**. This report has no
  paired, aligned predictions and metrics establishing that ablation; it
  makes no claim about a normalization effect.
- The systems share the same fixed test split, but they use different
  architectures, training history, and threshold-selection protocols. The
  XLM-R test-access deviation is also documented above.
- The per-seed standard deviations describe run-to-run variation on this one
  test set. The three seeds are not three independent test datasets.
- Saved aggregate tables alone do not provide uncertainty intervals or a
  paired significance test. No significance claim is made.
- Results depend on the supplied split, labels, and archived predictions;
  this comparison does not validate annotation quality or external
  population performance.

## Supplied artifacts

The extracted bundle is preserved in
[`outputs/team_evaluation/`](../outputs/team_evaluation/), including the
comparison CSVs and original visualizations. The reproducible checker is
[`src/evaluation/team_comparison.py`](../src/evaluation/team_comparison.py);
the focused integration test is
[`tests/test_team_evaluation.py`](../tests/test_team_evaluation.py).
