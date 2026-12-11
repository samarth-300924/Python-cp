import base64
import hashlib
import io
import os
import sqlite3
import tempfile
import uuid

import cv2
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from verifai import chat, model

app = Flask(__name__)
MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
DB = os.environ.get("VERIFAI_DB", os.path.join(os.environ.get("VERIFAI_DATA_DIR", "."), "verifai.db"))


def db():
    parent = os.path.dirname(os.path.abspath(DB))
    os.makedirs(parent, exist_ok=True)
    c = sqlite3.connect(DB, timeout=15)
    c.execute("PRAGMA busy_timeout=15000")
    c.execute("""CREATE TABLE IF NOT EXISTS verifications(
        id INTEGER PRIMARY KEY, sha256 TEXT, txn_id TEXT, amount TEXT,
        score REAL, verdict TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return c


@app.after_request
def security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


@app.errorhandler(413)
def too_big(_error):
    return jsonify(error="File is too large. The maximum upload size is 8 MB."), 413


@app.errorhandler(500)
def server_error(_error):
    app.logger.exception("Unhandled server error")
    return jsonify(error="The server could not complete that request. Please try again."), 500


@app.get("/health")
def health():
    return jsonify(status="ok", model_available=os.path.isfile(model.MODEL_PATH))


@app.post("/api/chat")
def chat_api():
    payload = request.get_json(silent=True) or {}
    msg = payload.get("message", "")
    if not isinstance(msg, str):
        return jsonify(error="Message must be text."), 400
    msg = msg.strip()[:500]
    if not msg:
        return jsonify(error="Type a question before sending."), 400
    return jsonify(reply=chat.reply(msg), chips=chat.CHIPS)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/verify")
def verify():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a screenshot to upload."), 400

    data = uploaded.read(MAX_UPLOAD + 1)
    if not data:
        return jsonify(error="The selected file is empty."), 400
    if len(data) > MAX_UPLOAD:
        return jsonify(error="File is too large. The maximum upload size is 8 MB."), 413

    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS:
                return jsonify(error="Unsupported image type. Please use PNG, JPG or WebP."), 415
            if image.width * image.height > MAX_PIXELS:
                return jsonify(error="Image dimensions are too large. Please use an image under 25 megapixels."), 413
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return jsonify(error="That file is not a valid PNG, JPG or WebP image."), 400

    suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
    with tempfile.NamedTemporaryFile(prefix="verifai_", suffix=suffix.get(Image.open(io.BytesIO(data)).format, ".img"), delete=False) as tmp:
        tmp.write(data)
        temp_path = tmp.name
    try:
        try:
            result = model.analyze(temp_path)
        except FileNotFoundError:
            return jsonify(error="The detection model is missing. Include models/verifai.joblib in the deployment."), 503
        except Exception:
            app.logger.exception("Screenshot analysis failed")
            return jsonify(error="Screenshot analysis failed. Try another PNG, JPG or WebP image."), 422
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            app.logger.warning("Could not remove temporary upload %s", temp_path)

    sha = hashlib.sha256(data).hexdigest()
    txn_id = result["info"].get("txn_id")
    with db() as conn:
        duplicate_file = conn.execute("SELECT 1 FROM verifications WHERE sha256=?", (sha,)).fetchone()
        duplicate_txn = txn_id and conn.execute(
            "SELECT 1 FROM verifications WHERE txn_id=? AND sha256!=?", (txn_id, sha)
        ).fetchone()
        conn.execute(
            "INSERT INTO verifications(sha256,txn_id,amount,score,verdict) VALUES(?,?,?,?,?)",
            (sha, txn_id, result["info"].get("amount"), result["score"], result["verdict"]),
        )

    if duplicate_txn:
        result["flags"].append("This transaction ID was previously submitted with a different image.")
    success, png = cv2.imencode(".png", result.pop("overlay"))
    if not success:
        return jsonify(error="Could not create the analysis heatmap. Please try again."), 500
    result.update(
        heatmap="data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii"),
        reused_file=bool(duplicate_file),
    )
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
