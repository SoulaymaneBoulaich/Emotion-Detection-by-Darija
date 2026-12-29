"""Serve the React application and team inference APIs from one origin."""
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from ui.app import DarijaBertInference, LABEL_ORDER, SEEDS, build_prediction_rows
from website.team import archive, baseline, read_table

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 16384
model = DarijaBertInference(str(ROOT.parent / "outputs/darija_bert/final_experiment_v1"))


@app.get("/")
@app.get("/results")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/assets/<path:name>")
def assets(name):
    return send_from_directory(ROOT / "assets", name)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Enter a sentence and select a model."), 400
    text = data.get("text")
    engine = data.get("engine", "darija")
    seed = data.get("seed", 42)
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        return jsonify(error="Use 1 to 1,000 characters."), 400
    if engine not in ("tfidf", "darija") or type(seed) is not int or seed not in SEEDS:
        return jsonify(error="Choose a listed model and checkpoint."), 400
    try:
        if engine == "tfidf":
            from src.models.baselines.tfidf_logreg import predict_tfidf_logreg
            _, scores = predict_tfidf_logreg(baseline(), [text.strip()])
            rows = [[42, label.title(), float(p), 0.5,
                     "Activated" if p >= 0.5 else "Not activated"]
                    for label, p in zip(LABEL_ORDER, scores[0])]
        else:
            rows = build_prediction_rows([model.predict(text.strip(), seed)])
        return jsonify(rows=rows)
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Inference failed. Check the runtime and checkpoint files, then retry."), 503


@app.get("/api/results")
def results():
    try:
        seed = int(request.args.get("seed", 42))
        sample = int(request.args.get("sample", 1))
    except ValueError:
        return jsonify(error="Enter a numeric seed and example number."), 400
    if seed not in SEEDS:
        return jsonify(error="Unknown checkpoint."), 400
    records = archive(seed)
    if not 1 <= sample <= len(records):
        return jsonify(error="Example outside the test split."), 400
    return jsonify(record=records[sample-1], sample=sample, count=len(records), seed=seed,
                   scores=read_table("outputs/team_evaluation/final_model_comparison.csv"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("DARIJA_PORT", "8765")), threaded=True)
