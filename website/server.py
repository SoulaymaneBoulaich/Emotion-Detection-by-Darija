"""Run locally with python -m website.server from the repository root."""
import os
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from ui.app import DarijaBertInference, build_prediction_rows, SEEDS

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 16384
model = DarijaBertInference(str(ROOT.parent / "outputs/darija_bert/final_experiment_v1"))

@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Enter a sentence and select a seed."), 400
    text, seed = data.get("text"), data.get("seed")
    if not isinstance(text, str) or not text.strip() or len(text) > 1000 or seed not in SEEDS:
        return jsonify(error="Use 1 to 1,000 characters and a listed seed."), 400
    try:
        if data.get("engine") == "tfidf":
            from src.models.baselines.tfidf_logreg import predict_tfidf_logreg
            _, scores = predict_tfidf_logreg(baseline(), [text.strip()])
            return jsonify(rows=[[42, label.title(), float(p), 0.5,
                                  "Activated" if p >= 0.5 else "Not activated"]
                                 for label, p in zip(LABEL_ORDER, scores[0])])
        result = model.predict(text.strip(), seed)
        return jsonify(rows=build_prediction_rows([result]))
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="The model could not load or run. Check the server log and model files, then retry."), 503

from flask import render_template_string
from website.team import archive, baseline, read_table
from ui.app import LABEL_ORDER

@app.get("/results")
def results():
    seed = request.args.get("seed", 42, type=int)
    index = request.args.get("sample", 1, type=int)
    if seed not in SEEDS:
        return "Unknown checkpoint", 400
    records = archive(seed)
    if not 1 <= index <= len(records):
        return "Unknown test example", 400
    return render_template_string(
        (ROOT / "results.html").read_text(encoding="utf-8"),
        row=records[index - 1], index=index, count=len(records), seed=seed,
        scores=read_table("outputs/team_evaluation/final_model_comparison.csv")
    )
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("DARIJA_PORT", "8765")), threaded=True)

