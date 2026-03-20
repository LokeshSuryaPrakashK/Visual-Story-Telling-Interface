"""
app.py  ──  Flask Web Application
===================================
Routes:
  GET  /           → upload page
  POST /generate   → run pipeline, return JSON
  GET  /result     → result page (reads from session)
  GET  /static/uploads/<f> → serve uploaded images

Run:
  python app.py
  open http://localhost:5000
"""

import os
import uuid
import json
from flask import (
    Flask, request, jsonify, render_template,
    send_from_directory, session,
)
from pipeline import run_pipeline

app = Flask(__name__)
app.secret_key     = "vstory-quantum-secret-2024"
UPLOAD_FOLDER      = os.path.join(os.path.dirname(__file__), "static", "uploads")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024   # 60 MB total

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed(filename):
    return ("." in filename and
            filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)


def save_file(file):
    ext      = file.filename.rsplit(".", 1)[1].lower()
    name     = f"{uuid.uuid4().hex}.{ext}"
    path     = os.path.join(UPLOAD_FOLDER, name)
    file.save(path)
    return path, name


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    files = request.files.getlist("images")

    if not files or len(files) < 2:
        return jsonify({"error": "Upload at least 2 images."}), 400
    if len(files) > 6:
        return jsonify({"error": "Maximum 6 images allowed."}), 400
    for f in files:
        if not allowed(f.filename):
            return jsonify({"error": f"Unsupported file: {f.filename}"}), 400

    # Save uploads
    paths, names = [], []
    try:
        for f in files:
            p, n = save_file(f)
            paths.append(p)
            names.append(n)
    except Exception as e:
        return jsonify({"error": f"Upload failed: {e}"}), 500

    # Run pipeline
    use_quantum = request.form.get("use_quantum", "true").lower() == "true"
    try:
        result = run_pipeline(paths, use_quantum=use_quantum)
    except Exception as e:
        for p in paths:
            try: os.remove(p)
            except: pass
        return jsonify({"error": f"Pipeline failed: {e}"}), 500

    session["last_result"] = json.dumps(result)
    return jsonify(result)


@app.route("/result")
def result():
    raw = session.get("last_result")
    if not raw:
        return render_template("index.html")
    return render_template("result.html", result=json.loads(raw))


@app.route("/static/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    print("Visual Storyteller  →  http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)