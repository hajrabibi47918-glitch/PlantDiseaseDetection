"""Flask web app - AI Based Plant Disease System (CIS-315 Final Project).

Run:  python app.py      then open http://127.0.0.1:5000
"""
import json

from flask import Flask, render_template, request

from src.disease_information import get_disease_info
from src.disease_predictor import MODELS_DIR, DiseasePredictor
from src.image_processor import ImageProcessor
from src.visualizer import ChartBuilder

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
app.secret_key = "plant-disease-demo"

processor = ImageProcessor()
predictor = DiseasePredictor()
charts = ChartBuilder()

LOW_CONFIDENCE = 0.50  # below this the result page warns the user
COMPARE_ALL = "Compare all models"


def _model_choices():
    models = predictor.available_models()
    return models + ([COMPARE_ALL] if len(models) > 1 else [])


def _run(model_name: str, img):
    batch = processor.to_batch(img, predictor.preprocess_mode(model_name))
    probs = predictor.predict_probs(model_name, batch)
    top = predictor.top_k(probs, 5)
    return {"model": model_name, "top": top, "best": top[0], "all": predictor.top_k(probs, len(probs))}


@app.route("/")
def index():
    return render_template("index.html", models=_model_choices(), classes=predictor.class_names)


@app.route("/predict", methods=["POST"])
def predict():
    def fail(msg):
        return render_template("index.html", models=_model_choices(), classes=predictor.class_names, error=msg), 400

    choice = request.form.get("model", "")
    if choice not in _model_choices():
        return fail("Please choose a valid model.")
    try:
        img = processor.load(request.files.get("image"))
        names = predictor.available_models() if choice == COMPARE_ALL else [choice]
        results = {n: _run(n, img) for n in names}
    except (ValueError, FileNotFoundError) as e:
        return fail(str(e))

    primary = max(results.values(), key=lambda r: r["best"]["prob"])
    best = primary["best"]
    ctx = {
        "image": processor.to_data_uri(img),
        "results": results,
        "primary": primary,
        "info": get_disease_info(best["label"]),
        "low_confidence": best["prob"] < LOW_CONFIDENCE,
        "chart": charts.probability_chart(primary["top"], f"Top predictions - {primary['model']}"),
        "compare_chart": charts.comparison_chart(predictor.class_names, results) if len(results) > 1 else None,
    }
    return render_template("result.html", **ctx)


@app.route("/dashboard")
def dashboard():
    hist_path = MODELS_DIR / "training_history.json"
    hist_charts = {}
    if hist_path.exists():
        hist_charts = charts.history_charts(json.loads(hist_path.read_text()))
    return render_template("dashboard.html", charts=hist_charts, classes=predictor.class_names,
                           models=predictor.available_models())


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", models=_model_choices(), classes=predictor.class_names,
                           error="Image is larger than 8 MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
