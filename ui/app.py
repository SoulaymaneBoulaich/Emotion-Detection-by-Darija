"""Gradio demo for the frozen DarijaBERT final-experiment checkpoints."""

from __future__ import annotations

import argparse
import gc
import json
import os
import threading
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from src.models.darija_bert.threshold_tuning import load_thresholds

LABEL_ORDER = ("anger", "disgust", "fear", "joy", "sadness", "surprise")
SEEDS = (42, 43, 44)
DISPLAY_NAMES = {
    "anger": "Anger",
    "disgust": "Disgust",
    "fear": "Fear",
    "joy": "Joy",
    "sadness": "Sadness",
    "surprise": "Surprise",
}


def label_order_matches(metadata: Mapping[str, Any]) -> bool:
    """Accept the JSON list representation of the canonical tuple label order."""
    return tuple(metadata.get("label_order", [])) == LABEL_ORDER


def build_prediction_rows(
    results: Sequence[Mapping[str, Any]],
) -> List[List[Any]]:
    """Convert genuine inference results into the UI's per-label table."""
    rows: List[List[Any]] = []
    for result in results:
        for index, label in enumerate(LABEL_ORDER):
            probability = float(result["probabilities"][index])
            threshold = float(result["thresholds"][label])
            rows.append(
                [
                    int(result["seed"]),
                    DISPLAY_NAMES[label],
                    probability,
                    threshold,
                    "Activated" if probability >= threshold else "Not activated",
                ]
            )
    return rows


def _probability_figure(results: Sequence[Mapping[str, Any]]):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(10, 4.5))
    labels = [DISPLAY_NAMES[label] for label in LABEL_ORDER]
    x = np.arange(len(labels))
    width = 0.75 / len(results)
    colors = ("#2b6cb0", "#38a169", "#dd6b20")

    for index, result in enumerate(results):
        offset = (index - (len(results) - 1) / 2.0) * width
        probabilities = np.asarray(result["probabilities"], dtype=float)
        thresholds = np.asarray(
            [result["thresholds"][label] for label in LABEL_ORDER],
            dtype=float,
        )
        bars = axis.bar(
            x + offset,
            probabilities,
            width,
            label=f"Seed {result['seed']}",
            color=colors[index],
        )
        axis.scatter(
            x + offset,
            thresholds,
            marker="_",
            s=180,
            linewidths=2,
            color="#1a202c",
            zorder=3,
        )
        for bar, probability, threshold in zip(bars, probabilities, thresholds):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                min(probability + 0.025, 1.02),
                f"{probability:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Probability")
    axis.set_title("Emotion probabilities (horizontal marks are frozen thresholds)")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


class DarijaBertInference:
    """Load at most one seed checkpoint at a time and infer on new text."""

    def __init__(self, experiment_dir: str):
        self.experiment_dir = os.path.abspath(experiment_dir)
        self._lock = threading.Lock()
        self._loaded_seed = None
        self._model = None
        self._tokenizer = None
        self._metadata = None
        self._thresholds = None
        self._device = None

    def _load_seed(self, seed: int) -> None:
        seed_dir = os.path.join(self.experiment_dir, f"seed_{seed}")
        metadata_path = os.path.join(seed_dir, "run_metadata.json")
        thresholds_path = os.path.join(seed_dir, "thresholds.json")
        checkpoint_path = os.path.join(seed_dir, "best_model.pt")
        for required_path in (metadata_path, thresholds_path, checkpoint_path):
            if not os.path.isfile(required_path):
                raise FileNotFoundError(
                    f"Required frozen experiment artifact not found: {required_path}"
                )

        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)
        if not label_order_matches(metadata):
            raise ValueError(
                f"Seed {seed} label order does not match {LABEL_ORDER}."
            )
        hyperparameters = metadata.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            raise ValueError(f"Seed {seed} metadata has no hyperparameters object.")
        for name in ("dropout", "batch_size", "max_length"):
            if name not in hyperparameters:
                raise ValueError(
                    f"Seed {seed} metadata is missing hyperparameter {name!r}."
                )
        thresholds = load_thresholds(thresholds_path)

        import torch
        from transformers import AutoTokenizer

        from src.models.darija_bert.model import DarijaBertClassifier
        from src.models.darija_bert import train as train_module

        if tuple(train_module.LABEL_ORDER) != LABEL_ORDER:
            raise ValueError("The training module's emotion label order has changed.")

        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        device = train_module.resolve_device()
        tokenizer = AutoTokenizer.from_pretrained(metadata["model_name"])
        model = DarijaBertClassifier(
            model_name=metadata["model_name"],
            dropout=float(hyperparameters["dropout"]),
            num_labels=len(LABEL_ORDER),
        )
        model.to(device)
        train_module._load_checkpoint(model, checkpoint_path, device)
        model.eval()

        self._loaded_seed = seed
        self._model = model
        self._tokenizer = tokenizer
        self._metadata = metadata
        self._thresholds = thresholds
        self._device = device

    def predict(self, text: str, seed: int, *, explain: bool = False) -> Dict[str, Any]:
        if seed not in SEEDS:
            raise ValueError(f"Seed must be one of {SEEDS}, got {seed}.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a non-empty Moroccan Darija sentence.")

        with self._lock:
            if self._loaded_seed != seed:
                self._load_seed(seed)

            import torch

            from src.models.darija_bert.data import EmotionDataset, make_loader
            from src.models.darija_bert import train as train_module

            zeros = np.zeros((1, len(LABEL_ORDER)), dtype=np.float32)
            dataset = EmotionDataset([text], zeros, np.zeros_like(zeros))
            loader = make_loader(
                dataset,
                self._tokenizer,
                batch_size=int(self._metadata["hyperparameters"]["batch_size"]),
                max_length=int(self._metadata["hyperparameters"]["max_length"]),
                shuffle=False,
            )
            trace = {}
            hook = None
            if explain:
                batch = next(iter(loader))
                ids = batch["input_ids"][0].tolist()
                mask = batch["attention_mask"][0].tolist()
                trace = {"tokens": self._tokenizer.convert_ids_to_tokens(ids),
                         "ids": ids, "mask": mask}
                loader = [batch]

                def capture_head(module, inputs, output):
                    vector = inputs[0][0].detach().float().cpu()
                    trace.update(cls_width=vector.numel(), cls_preview=vector[:8].tolist(),
                                 logits=output[0].detach().float().cpu().tolist())

                hook = self._model.classifier.register_forward_hook(capture_head)
            try:
                probabilities = train_module.predict(self._model, loader, self._device)
            finally:
                if hook is not None:
                    hook.remove()
            if probabilities.shape != (1, len(LABEL_ORDER)):
                raise ValueError(
                    "Model returned an unexpected probability shape: "
                    f"{probabilities.shape}."
                )
            values = probabilities[0].astype(float)
            if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
                raise ValueError("Model returned invalid emotion probabilities.")

            return {
                "seed": seed,
                "probabilities": values,
                "thresholds": dict(self._thresholds),
                "model_name": self._metadata["model_name"],
                "checkpoint": os.path.join(
                    self.experiment_dir, f"seed_{seed}", "best_model.pt"
                ),
                "device": str(self._device),
                **({"trace": trace} if explain else {}),
            }


def create_demo(experiment_dir: str):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "The live demo requires Gradio. Install it with `pip install gradio`."
        ) from exc

    inference = DarijaBertInference(experiment_dir)

    def run_prediction(text: str, selected_seed: str):
        if not text or not text.strip():
            raise gr.Error("Enter a Moroccan Darija sentence first.")
        seeds = list(SEEDS) if selected_seed == "Compare all seeds" else [int(selected_seed)]
        results = [inference.predict(text, seed) for seed in seeds]
        rows = build_prediction_rows(results)
        activated = []
        for result in results:
            labels = [
                DISPLAY_NAMES[label]
                for index, label in enumerate(LABEL_ORDER)
                if result["probabilities"][index] >= result["thresholds"][label]
            ]
            activated.append(
                f"**Seed {result['seed']}:** {', '.join(labels) if labels else 'No labels activated'}"
            )
        info = (
            f"**Model:** `{results[0]['model_name']}`  \n"
            f"**Checkpoint:** `{results[0]['checkpoint']}`  \n"
            f"**Device:** `{results[0]['device']}`  \n"
            f"**Input:** {text!r}  \n\n"
            + "\n\n".join(activated)
        )
        return info, rows, _probability_figure(results)

    with gr.Blocks(title="DarijaBERT Emotion Demo") as demo:
        gr.Markdown(
            "# DarijaBERT — Moroccan Darija emotion demo\n"
            "Enter a sentence to see six independent emotion probabilities. "
            "More than one emotion can be activated at once."
        )
        gr.Markdown(
            "> **Interpretation warning:** Predictions are not guaranteed to match "
            "human interpretation, especially for ambiguous, sarcastic, or "
            "context-dependent Darija text. This demonstration is not evidence "
            "of model accuracy."
        )
        with gr.Row():
            text = gr.Textbox(
                label="Moroccan Darija sentence",
                lines=3,
                placeholder="Type a sentence in Darija…",
            )
            selected_seed = gr.Dropdown(
                choices=[str(seed) for seed in SEEDS] + ["Compare all seeds"],
                value="42",
                label="Frozen model seed",
            )
        submit = gr.Button("Predict emotions", variant="primary")
        result_info = gr.Markdown()
        table = gr.Dataframe(
            headers=[
                "Seed",
                "Emotion",
                "Probability",
                "Frozen threshold",
                "Activation",
            ],
            datatype=["number", "str", "number", "number", "str"],
            interactive=False,
            label="Per-emotion results",
        )
        plot = gr.Plot(label="Probabilities and thresholds")
        submit.click(
            run_prediction,
            inputs=[text, selected_seed],
            outputs=[result_info, table, plot],
        )
        text.submit(
            run_prediction,
            inputs=[text, selected_seed],
            outputs=[result_info, table, plot],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        required=True,
        help="Path to final_experiment_v1 containing seed_42/43/44 artifacts.",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a shareable Gradio URL (use only when you intend to expose the demo).",
    )
    args = parser.parse_args()
    app = create_demo(args.experiment_dir)
    app.launch(
        share=args.share,
        server_name="0.0.0.0" if args.share else None,
    )


if __name__ == "__main__":
    main()