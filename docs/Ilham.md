# Moroccan Darija data and XLM-R comparison

Fares Ilham · BRIGHTER / SemEval 2025 Task 11 Track A

Run `python -m src.data_pipeline.build_splits` from the repository root. The builder keeps IDs starting with ary in official order, rejects duplicate IDs and validates six binary labels. It writes paired CSVs in data/processed/ary_raw and data/processed/ary_normalized.

| Split | Rows | Arabic only | Latin only | Mixed | Median words | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1608 | 1313 | 279 | 16 | 12 | 919 |
| Dev | 267 | 208 | 53 | 6 | 12 | 148 |
| Test | 812 | 667 | 136 | 9 | 12 | 459 |

The script audit excludes URLs and handles. The 31 mixed-script examples indicate possible code-switching. A single script can also encode multiple languages, including Darija written in Latin letters. Script counts cannot establish language identity.

| Split | Anger | Disgust | Fear | Joy | Sadness | Surprise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 380 | 66 | 119 | 302 | 246 | 246 |
| Dev | 63 | 11 | 20 | 50 | 41 | 39 |
| Test | 193 | 39 | 63 | 152 | 128 | 129 |

Labels can overlap. Disgust has only 11 positive development examples, making its threshold sensitive to individual predictions. See data/processed/ary_audit.json for length statistics.

## Reference experiment

Install requirements.txt and run `python -m src.models.second_encoder.train` on a GPU after building the splits. Alternatively use notebooks/Ilham_XLM_R.ipynb with the supplied archive. The raw split is the reference input. The paired normalized split is available for the team's DarijaBERT ablation.

The shared training engine fine-tunes FacebookAI/xlm-roberta-base with six binary cross-entropy outputs. The 12 sampled configurations vary learning rate, batch size, epochs and maximum length. Selection uses development macro-F1 over anger, fear, joy and sadness after per-label threshold tuning. Seeds 42, 43 and 44 each use their own development thresholds before test inference. The summary reports means and population standard deviations, including six-label micro-F1.

Results go to outputs/second_encoder/raw/summary.csv locally. Use a fresh --output-root when changing inputs or training code. The offline test in tests/test_ilham.py uses synthetic examples and a miniature random encoder. Its scores have no experimental significance.

## Completed Colab run on raw text

All 12 trials completed. Trial 2 scored 58.81% on development with learning rate 5e-5, batch size 16, 8 epochs and maximum length 128. Each seed used development thresholds. All 812 test IDs and gold labels matched the official split for every seed. Recalculation from predictions confirmed the following percentages.

| Seed | Four-emotion macro-F1 | Six-label micro-F1 |
| --- | ---: | ---: |
| 42 | 53.62 | 50.48 |
| 43 | 54.83 | 52.56 |
| 44 | 56.26 | 52.19 |
| Mean ± population SD | 54.90 ± 1.08 | 51.74 ± 0.91 |

Six-label macro-F1 was 48.36 ± 1.73%. Each column below averages the three seed-level scores independently.

| Emotion | Precision | Recall | F1 ± SD | Positive examples |
| --- | ---: | ---: | ---: | ---: |
| Anger | 50.24 | 59.59 | 54.43 ± 2.49 | 193 |
| Disgust | 29.28 | 40.17 | 33.70 ± 7.85 | 39 |
| Fear | 33.91 | 55.03 | 41.93 ± 1.72 | 63 |
| Joy | 58.99 | 69.74 | 63.53 ± 2.87 | 152 |
| Sadness | 60.45 | 60.16 | 59.73 ± 2.82 | 128 |
| Surprise | 38.30 | 38.76 | 36.84 ± 5.03 | 129 |

Joy scored highest. Disgust had the smallest positive sample and the most variation across seeds.

**Protocol deviation.** The original training helper also computed fixed-threshold test scores during search and before final threshold tuning. Selection used development scores only. This run therefore did not meet the planned single test evaluation per seed. The updated XLM-R runner defers test access until thresholds are fixed. The reported results come from the original run.

## Comparison on the Moroccan BRIGHTER test split

Scores in percent. Macro-F1 covers anger, fear, joy and sadness. Micro-F1 pools all six labels. For the three neural models, dispersion is the population standard deviation across seeds 42, 43 and 44. The deterministic baselines ran once.

| Model | Target macro-F1 | Micro-F1 |
| --- | ---: | ---: |
| DarijaBERT (reported reference) | 56.38 ± 1.12 | 53.84 ± 1.54 |
| XLM-RoBERTa | 54.90 ± 1.08 | 51.74 ± 0.91 |
| Character TF-IDF + logistic regression | 48.49 | 44.96 |
| BiLSTM (final Colab run) | 26.12 ± 4.16 | 28.50 ± 1.02 |
| Per-label majority | 0.00 | 0.00 |

XLM-R gained 6.41 macro-F1 points over TF-IDF and 28.78 over BiLSTM. Its largest gain over TF-IDF was for disgust (+16.16 points), while fear was slightly lower (−0.44). Disgust remained the hardest label for XLM-R. The reported DarijaBERT advantage of 1.48 macro-F1 points and 2.10 micro-F1 points is descriptive. Three seeds do not establish statistical significance.

| F1 (%) | XLM-R | TF-IDF | BiLSTM |
| --- | ---: | ---: | ---: |
| Anger | 54.43 | 47.40 | 35.42 |
| Disgust | 33.70 | 17.54 | 1.80 |
| Fear | 41.93 | 42.37 | 8.23 |
| Joy | 63.53 | 50.31 | 34.12 |
| Sadness | 59.73 | 53.88 | 26.72 |
| Surprise | 36.84 | 34.51 | 9.13 |

The [Colab predictions](../outputs/colab_baselines/test_predictions.csv) cover the same 812 IDs for TF-IDF, majority and the selected BiLSTM seed. BiLSTM means and population deviations use all three [seed records](../outputs/colab_baselines/metrics.json). The [original report](tasnim_final_evaluation.md) uses sample deviations. The [DarijaBERT report](darija_bert/handoff/DarijaBERT_Results_Package.docx) supplies aggregate BRIGHTER scores only. Its individual predictions were unavailable for ID alignment. Threshold policies also differ across models, so the comparison evaluates complete systems.

### Archived run

The [Colab summary](../outputs/xlmr_colab/summary.csv), [search trials](../outputs/xlmr_colab/search/search_results.csv) and seed folders are archived separately so fresh runs cannot resume from published results. Use [experiment.json](../outputs/xlmr_colab/experiment.json) for label order. The original per-seed config logs captured the last batch tensor in the labels field. The fixed-threshold scores in seed summaries differ from the tuned results in metrics.json.

To build the notebook upload from the repository root, run `git archive --format=zip -o ilham_colab.zip HEAD src configs data/raw/ary requirements.txt LICENSE` after checking out this branch.
