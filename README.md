# Beyond Sentiment

**Beyond Sentiment** is an academic Deep Learning project for multi-label
emotion detection in Moroccan Darija. The project compares classical,
neural, and transformer-based systems, preserves reproducible experiment
artifacts, and provides two interactive interfaces for real DarijaBERT
inference.

## Project overview and objectives

Moroccan Darija is commonly written in Arabic script or Latin characters
(Arabizi), often with code-switching, spelling variation, sarcasm, and
implicit emotional meaning. These properties make emotion detection more
difficult than a standard single-label text classification task.

Beyond Sentiment treats emotion detection as a **multi-label** problem:
multiple emotion categories may be present in the same message. The project
aims to:

- compare majority, TF-IDF, recurrent neural, and transformer approaches;
- evaluate predictions on the official Moroccan BRIGHTER (`ary`) test split;
- preserve test artifacts, thresholds, metrics, and reproducible evaluation
  code;
- provide a usable web interface for text and batch analysis; and
- document limitations and reproducibility decisions transparently.

## Dataset and preprocessing

The official Moroccan Arabic splits are stored in:

- `data/raw/ary/train.csv`
- `data/raw/ary/dev.csv`
- `data/raw/ary/test.csv`

The supplied split contains 1,608 training, 267 development, and 812 test
examples. The preprocessing and split pipeline is implemented under
`src/data_pipeline/`, and the verified data audit is stored in
`data/processed/ary_audit.json`.

The repository preserves both raw and normalized-data workflows for
experimentation. Dataset building validates IDs, labels, text, duplicates,
and the six-label schema before producing paired outputs.

## Emotion categories

The system predicts six independent labels:

1. Anger
2. Disgust
3. Fear
4. Joy
5. Sadness
6. Surprise

Labels are independent rather than mutually exclusive. A message may activate
multiple labels or no label. The target macro-F1 used in the comparative
report averages anger, fear, joy, and sadness; all-label micro-F1 pools all
six labels.

## ML architecture

```mermaid
flowchart LR
    A[Darija text<br/>Arabic or Arabizi] --> B[Validation and preprocessing]
    B --> C[Train / development / test splits]
    C --> D[Five evaluated systems]
    D --> E[Per-label probabilities or decisions]
    E --> F[Thresholding and multi-label evaluation]
    F --> G[Saved metrics and predictions]
    G --> H[Beyond Sentiment web application]

    D --> D1[Majority baseline]
    D --> D2[TF-IDF + Logistic Regression]
    D --> D3[BiLSTM]
    D --> D4[DarijaBERT]
    D --> D5[XLM-RoBERTa]
```

DarijaBERT uses a pretrained DarijaBERT encoder, a CLS representation, dropout,
and a six-output linear classification head. Raw logits are converted to
probabilities for per-label threshold decisions. The frozen experiment
checkpoints and development-tuned thresholds are preserved under
`outputs/darija_bert/final_experiment_v1/`.

## Evaluated models

| Model | Implementation |
|---|---|
| Majority baseline | Independent per-label majority-class decisions |
| TF-IDF + Logistic Regression | Character 2-5-gram TF-IDF with one-vs-rest logistic regression |
| BiLSTM | PyTorch bidirectional LSTM with learned embeddings and six outputs |
| DarijaBERT | Fine-tuned pretrained DarijaBERT encoder with six independent outputs |
| XLM-RoBERTa | Fine-tuned `FacebookAI/xlm-roberta-base` with development-tuned thresholds |

## Verified comparative results

The following results are the reproducible saved-system comparison on the
812-example Moroccan `ary` test split. Neural-model values are means across
seeds 42, 43, and 44; deterministic baselines ran once.

| Model | Target macro-F1 | All-label micro-F1 |
|---|---:|---:|
| DarijaBERT | 0.5638 ± 0.0137 | 0.5384 ± 0.0188 |
| XLM-RoBERTa | 0.5490 ± 0.0132 | 0.5174 ± 0.0111 |
| TF-IDF + Logistic Regression | 0.4849 ± 0.0000 | 0.4496 ± 0.0000 |
| BiLSTM | 0.2612 ± 0.0509 | 0.2850 ± 0.0124 |
| Majority | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

DarijaBERT achieved the highest verified saved-system target macro-F1. The
comparison is descriptive: three seeds on one test split do not establish
statistical significance or broad population-level generalization. Complete
protocol and limitation details are in
[docs/team_evaluation_results.md](docs/team_evaluation_results.md).

The repository also preserves:

- [Baseline metrics and charts](outputs/baselines/)
- [Colab baseline artifacts](outputs/colab_baselines/)
- [DarijaBERT final experiment artifacts](outputs/darija_bert/final_experiment_v1/)
- [External DarijaBERT evaluation](outputs/darija_bert/external_evaluation_v3/)
- [XLM-RoBERTa artifacts](outputs/xlmr_colab/)
- [Five-system comparison artifacts](outputs/team_evaluation/)
- [Per-emotion F1 chart](outputs/team_evaluation/per_emotion_comparison.png)
- [Final model comparison chart](outputs/team_evaluation/final_model_comparison.png)
- [Comparative error analysis](outputs/team_evaluation/comparative_error_analysis.png)

## Beyond Sentiment web application

The repository includes:

- `ui/beyond_sentiment.py`: FastAPI application with a responsive single-page
  interface and real DarijaBERT API endpoints.
- `ui/app.py`: Gradio demonstration for checkpoint, seed, probability,
  threshold, and activation inspection.

The Beyond Sentiment interface supports:

- single-message emotional analysis;
- CSV batch analysis up to 200 non-empty messages;
- multi-label results and emotion summaries;
- customer-insight dashboard generation;
- emotion filtering and text search;
- CSV export of the currently filtered results; and
- Arabic-script and Arabizi input.

The application uses actual model inference. No predictions are fabricated.
No temporary Cloudflare URL is treated as a permanent deployment endpoint.

## Installation

Use Python 3.10 or later and create an isolated environment:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For a Linux/macOS shell:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run commands from the repository root.

### CPU and GPU requirements

- Data processing, tests, baseline evaluation, and FastAPI interface validation
  can run on CPU.
- Full transformer training is GPU-oriented and may require substantial RAM,
  disk space, and CUDA-compatible hardware.
- Saved checkpoints can be loaded for CPU inference, but CPU inference is
  slower than GPU inference.
- The repository contains approximately 590 MB Git LFS checkpoint objects per
  DarijaBERT seed.

## Git LFS checkpoint retrieval

Install Git LFS once:

```powershell
git lfs install
```

Clone or fetch without automatically materializing LFS objects:

```powershell
$env:GIT_LFS_SKIP_SMUDGE="1"
git clone https://github.com/SoulaymaneBoulaich/Emotion-Detection-by-Darija.git
Set-Location Emotion-Detection-by-Darija
```

Retrieve only one required seed checkpoint:

```powershell
git lfs pull --include="outputs/darija_bert/final_experiment_v1/seed_42/best_model.pt"
```

The same pattern works for seeds 43 or 44. To retrieve only the required
checkpoint, change only the seed number in the include pattern. Small text
artifacts such as `thresholds.json`, `run_metadata.json`, predictions, and
metrics are ordinary tracked files and are available without pulling every
LFS object.

## Run reproducible evaluation

Run the reproducible team evaluation audit:

```powershell
python -m src.evaluation.team_comparison
```

Run the test suite:

```powershell
python -m pytest
```

Run Python syntax compilation:

```powershell
python -m compileall -q audit_data.py src ui tests
```

Re-run the baseline experiment:

```powershell
python -m src.models.baselines.run_experiments `
  --seeds 42 43 44 --epochs 10 --device cpu `
  --data-dir data/raw/ary --output-dir outputs/baselines
```

The baseline command is computational and writes experiment outputs; it does
not modify frozen DarijaBERT checkpoints or thresholds.

## Launch the Beyond Sentiment FastAPI application

The FastAPI application requires a real `DarijaBertInference` implementation.
The production entry point loads the frozen experiment directory by default:

```powershell
python -c "import uvicorn; from ui.beyond_sentiment import create_app; uvicorn.run(create_app(), host='127.0.0.1', port=8000)"
```

Open:

- Application: `http://127.0.0.1:8000`
- Health endpoint: `http://127.0.0.1:8000/api/health`

The interface requires the checkpoint artifacts referenced by
`ui/beyond_sentiment.py`; pull the required LFS checkpoint before starting it
with real inference.

## Launch the Gradio DarijaBERT demonstration

The Gradio interface requires a local experiment directory containing
`seed_42`, `seed_43`, and `seed_44` artifacts:

```powershell
python -m ui.app --experiment-dir outputs/darija_bert/final_experiment_v1
```

To expose a temporary public sharing URL for a short demo:

```powershell
python -m ui.app --experiment-dir outputs/darija_bert/final_experiment_v1 --share
```

`--share` creates a temporary shareable URL and must not be documented or
presented as a permanent deployment link.

## Persistent deployment recommendation

The practical persistent option is to package the existing Python application
as a container and deploy it as a long-running web service on a platform that
supports a persistent process, environment variables, HTTPS, health checks,
and a persistent or prebuilt model artifact strategy.

Suitable deployment classes include:

- a container service on Azure Container Apps or AWS ECS;
- a managed container platform such as Render or Railway; or
- a VM-based deployment with Docker and a reverse proxy.

The deployment must:

1. install `requirements.txt`;
2. retrieve the required checkpoint into the image or mounted storage;
3. load `ui/beyond_sentiment.py` with the real frozen DarijaBERT backend;
4. expose port 8000;
5. configure `/api/health` as the health check;
6. use HTTPS and secure environment management; and
7. keep model artifacts immutable and separate from application releases.

The repository does not yet contain a production container, infrastructure
configuration, or verified public deployment URL. A deployment URL should only
be published after a service is provisioned, checkpoint loading is verified,
the health and inference paths are tested, and operational monitoring is
configured.

## Scientific limitations

- Three seeds on a shared fixed test split do not establish statistical
  significance or broad generalization.
- The target macro-F1 and all-label micro-F1 have different label scopes.
- Development-tuned thresholds may differ across seeds and models.
- The XLM-RoBERTa archived search procedure includes a documented test-access
  deviation; the reported final results use the saved tuned-threshold
  predictions.
- Disgust is rare in the supplied test split and remains sensitive to
  individual predictions.
- Arabizi may contain mixed-language or spelling variants that are difficult
  for models trained primarily on a particular representation.
- Implicit emotion, sarcasm, context, and culturally situated meanings may
  not be captured by a short text-only input.
- No emotion label should be interpreted as a definitive statement about a
  person's internal state.
- External evaluation limitations and split-overlap concerns are documented
  in [docs/external_evaluation_and_demo.md](docs/external_evaluation_and_demo.md).

## Repository structure

```text
configs/          Experiment configuration
data/             Official splits, processed audits, and presentation examples
docs/             Scientific reports and DarijaBERT handoff documentation
notebooks/        Historical team notebooks and completed experiments
outputs/          Metrics, predictions, figures, comparisons, and checkpoints
src/              Data pipeline, models, evaluation, and reproducibility code
tests/            Automated test suite
ui/               Gradio and FastAPI user interfaces
```

## Team contributions

The repository history and project reports identify the following verified
team contributions:

- **Soulaymane Boulaich** — project scaffold, DarijaBERT integration,
  DarijaBERT evaluation and demo work, and the web application integration
  history.
- **Tasnim Touil** — baseline implementation and evaluation, Colab baseline
  artifacts and error analysis, reproducible team-comparison audit,
  Beyond Sentiment application, and final UI integration.
- **Fares Ilham** — Moroccan Darija data pipeline, XLM-RoBERTa experiments,
  notebooks, and verified Colab results.

Detailed evidence is preserved in commit history and:

- [Baseline and team evaluation](docs/team_evaluation_results.md)
- [Tasnim final evaluation](docs/tasnim_final_evaluation.md)
- [Ilham data and XLM-R report](docs/Ilham.md)
- [DarijaBERT external evaluation and demo](docs/external_evaluation_and_demo.md)

## References

- BRIGHTER / SemEval 2025 Task 11 Track A materials referenced by the
  repository.
- Project reports and code under `docs/`, `src/`, `outputs/`, and `notebooks/`.
- DarijaBERT and XLM-RoBERTa model identifiers referenced in the experiment
  configuration and source code.

## License

This project is distributed under the
[MIT License](LICENSE).
