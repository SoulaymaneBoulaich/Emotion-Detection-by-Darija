# Emotion Detection in Moroccan Darija

This project compares multi-label emotion classifiers on the six BRIGHTER
Moroccan Arabic labels: anger, disgust, fear, joy, sadness, and surprise.
The primary macro-F1 averages anger, fear, joy, and sadness; micro-F1 uses all
six labels. The official train, dev, and test CSV files are in
`data/raw/ary/`.

## Run the baselines

Install the dependencies and run from the project root:

```powershell
python -m pip install -r requirements.txt
python -m src.models.baselines.run_experiments
```

By default, the BiLSTM trains for 10 epochs with seeds 42, 43, and 44. To
change the training duration, device, seeds, or output location:

```powershell
python -m src.models.baselines.run_experiments `
  --epochs 10 --seeds 42 43 44 --device cpu `
  --data-dir data/raw/ary --output-dir outputs/baselines
```

The runner fits a character 2-5-gram TF-IDF/logistic-regression baseline and
per-label majority baseline on train, and reports their test results alongside
the BiLSTM. The BiLSTM checkpoint for plots, error analysis, and attributions
is selected using dev target macro-F1. Test predictions are thresholded at
0.5. Seed aggregates use sample standard deviation (zero for a single-run
deterministic baseline).

Outputs include `metrics.json`, per-seed `training_history.json`, test
predictions, grouped `error_groups.json`, an editable misclassification CSV,
and plots for per-emotion F1,
training curves, gold/predicted label co-occurrence, and confusion on
single-emotion gold examples. Misclassification causes are heuristic hints,
not definitive annotations; review `bilstm_errors.csv` manually. Up to ten
BiLSTM errors receive token-level Captum Integrated Gradients by default;
set `--attribution-samples 0` to skip this step.
The checked-in summary report is [docs/baseline_results.md](docs/baseline_results.md).

Run the test suite from the project root with:

```powershell
python -m pytest
```
