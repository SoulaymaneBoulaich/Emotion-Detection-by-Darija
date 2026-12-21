# DarijaBERT external evaluation and presentation demo

## Current evidence and status

The supplied `FinalTouches.ipynb` records a successful v2 inference pass: seeds
42, 43, and 44 each produced 156 rows, for 468 rows total. Its next evaluation
cell failed because it filtered all three seeds together and asserted that the
result contained 127 aligned examples. The combined table correctly contains
127 aligned rows *per seed* (381 rows total); each seed must be evaluated
separately.

The notebook records the 156-example test split as 43 Angry, 63 Happy, 21 Sad,
and 29 Neutral. Two rows with missing or empty transcriptions were excluded.
The notebook contains inference summaries but not the row-level prediction
CSVs or model checkpoint files in this checkout. Consequently, this code does
not claim metric values or a locally verified live inference. Run the commands
below where the Google Drive files are mounted to generate actual results.

## External evaluation

The evaluator reads `seed_42_predictions.csv`, `seed_43_predictions.csv`, and
`seed_44_predictions.csv` from the existing v2 inference folder. It checks the
same 156 sample IDs, labels, and text order across runs; validates the saved
probabilities and binary predictions against each seed's original frozen
`thresholds.json`; and writes only summary artifacts to a new directory. It
does not tune thresholds, copy input text, change predictions, or use Neutral
as a negative gold label.

In Colab, after mounting Drive and checking out this repository, run:

```bash
python -m pip install matplotlib scikit-learn
python -m src.models.darija_bert.external_evaluation \
  --prediction-dir "/content/drive/MyDrive/darija-emotion/outputs/darija_bert/external_evaluation_v2" \
  --experiment-dir "/content/drive/MyDrive/darija-emotion/outputs/darija_bert/final_experiment_v1" \
  --output-dir "/content/drive/MyDrive/darija-emotion/outputs/darija_bert/external_evaluation_v3"
```

The output directory must be fresh or empty. The evaluator refuses to
overwrite existing files. It produces:

- Per-seed threshold-based one-vs-rest precision, recall, F1, support,
  accuracy, and macro/micro F1 for anger, joy, and sadness.
- Per-seed three-class argmax accuracy, per-class metrics, and confusion
  matrices. This is a diagnostic single-class projection among anger, joy,
  and sadness, not the model's native multilabel prediction behavior.
- Per-seed neutral probability distributions and activation rates for all six
  outputs, plus no-activation and target-label-activation rates.
- CSV/JSON metric summaries, per-seed confusion-matrix CSVs, and PNG plots.
- Evaluation metadata recording mappings, exclusions, frozen-threshold
  methodology, and known split limitations.

Means and population standard deviations (`ddof=0`) summarize the three
trained seeds. They describe run-to-run variation on the same examples; they
are not estimates from three independent test datasets, and the 468
prediction rows must not be pooled as independent examples.

## Live demo

The Gradio interface loads the existing `best_model.pt`, `thresholds.json`, and
`run_metadata.json` for the chosen seed. It performs real inference with the
six-output DarijaBERT classifier and displays probabilities, frozen
thresholds, activation state, checkpoint details, and the activated labels.
“Compare all seeds” runs the same entered sentence through each checkpoint.
Only one checkpoint is kept in memory at a time.

In Colab, with the checkpoint folder mounted:

```bash
python -m pip install gradio matplotlib
python -m ui.app \
  --experiment-dir "/content/drive/MyDrive/darija-emotion/outputs/darija_bert/final_experiment_v1" \
  --share
```

The `--share` flag exposes a temporary shareable Gradio URL. Omit it when a
local interface is sufficient. Predictions are not guaranteed to match human
interpretation, especially for ambiguous, sarcastic, or context-dependent
Darija text. The demo is for presentation and does not demonstrate model
accuracy.

## Illustrative examples and annotation

`data/external/presentation_examples.csv` contains nine Darija examples for
anger-, joy-, sadness-, fear-, disgust-, surprise-, ambiguity-, sarcasm-, and
multiple-emotion scenarios. They are illustrative prompts, not validated
examples or labeled ground truth. The `coverage_scenario` column indicates
what a presenter may discuss; it is not an annotation.

`data/external/presentation_annotation_template.csv` is intentionally blank
apart from example IDs. For independent human annotation:

1. Give each annotator a separate copy and assign a stable `annotator_id`.
2. Annotate each of the six labels independently as `1` (present), `0`
   (not present), or leave blank when uncertain; record confidence and notes.
3. Keep original annotator sheets unchanged.
4. Compare disagreements after independent annotation and record adjudicated
   decisions in a separate file with the adjudicator and rationale.
5. Do not describe these examples as validated until this process is complete.

## Scientific limitations

- The external dataset annotates Angry, Happy, Sad, and Neutral, while the
  model outputs anger, disgust, fear, joy, sadness, and surprise. Only the
  direct Angry/anger, Happy/joy, and Sad/sadness mappings are evaluated as
  class ground truth.
- Neutral has no model output. Its examples are descriptive-only for
  probabilities and frozen-threshold activations; no Neutral accuracy or F1
  is computed, and Neutral is not assumed to be negative for every emotion.
- The notebook audit reports speaker-disjoint splits but session overlap:
  four train/test shared sessions and three validation/test shared sessions.
  It also reports one shared train/test transcription. This limits claims of
  independence and should be disclosed in the presentation.
- The argmax view forces one of three labels and is not equivalent to the
  model's six-label independent-threshold behavior.
- Three seeds are repeated runs on the same fixed split, not independent
  datasets. Results do not establish broad population-level performance.
- No checkpoint was retrained, threshold retuned, or original training or
  inference artifact modified by this implementation.
