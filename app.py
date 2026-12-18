"""Flask routes for the FraudLens educational prototype; ChatGPT-assisted implementation."""
from pathlib import Path
import csv
import io
import json
from flask import Flask, jsonify, render_template, request, send_from_directory
from src.inference import FraudDetector
from src.preprocessing import RAW_FEATURES, PCA_FEATURES, InputError

ROOT = Path(__file__).resolve().parent
MAX_ROWS = 10000
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
detector = FraudDetector()
examples = json.loads((ROOT / "examples" / "transactions.json").read_text())

@app.get("/")
def index():
    return render_template("index.html", pca=PCA_FEATURES, examples=examples,
                           threshold=detector.threshold, features=RAW_FEATURES,
                           parameters=detector.parameter_count)

@app.get("/api/health")
def health():
    return jsonify(status="ready", model="PyTorch MLP", device="cpu", threshold=detector.threshold)

@app.post("/api/predict")
def predict():
    row = request.get_json(silent=True)
    if not isinstance(row, dict):
        raise InputError("Send a valid transaction with all required fields.")
    results, elapsed = detector.predict([row])
    return jsonify(**results[0], elapsed_ms=elapsed)

@app.post("/api/batch")
def batch():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename:
        raise InputError("Choose a CSV file to analyse.")
    if not uploaded.filename.lower().endswith(".csv"):
        raise InputError("Only .csv files are accepted.")
    try:
        reader = csv.DictReader(io.StringIO(uploaded.read().decode("utf-8-sig"), newline=""))
        if not reader.fieldnames:
            raise InputError("The CSV is empty or has no header.")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise InputError("CSV headers must be unique.")
        missing = [f for f in RAW_FEATURES if f not in reader.fieldnames]
        if missing:
            raise InputError("Missing columns: " + ", ".join(missing))
        rows = []
        for i, row in enumerate(reader, 1):
            if i > MAX_ROWS:
                raise InputError(f"Maximum {MAX_ROWS:,} rows per upload.")
            if None in row:
                raise InputError(f"Row {i}: unexpected extra values.")
            from src.preprocessing import validate
            try:
                rows.append(validate(row))
            except InputError as exc:
                raise InputError(f"Row {i}: {exc}") from None
    except (UnicodeDecodeError, csv.Error):
        raise InputError("The file could not be read as a UTF-8 CSV.") from None
    results, elapsed = detector.predict(rows)
    flagged = sum(r["prediction"] for r in results)
    return jsonify(results=results, total=len(results), flagged=flagged, elapsed_ms=elapsed)

@app.get("/example.csv")
def example_csv():
    return send_from_directory(ROOT / "examples", "sample_transactions.csv", as_attachment=True)

@app.errorhandler(InputError)
def invalid(err):
    return jsonify(error=str(err)), 400

@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File is too large. Limit: 20 MB."), 413

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
