from pathlib import Path
import tempfile
import uuid

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from inference.predict import DeepfakePredictor
from inference.video_predict import DeepfakeVideoPredictor
from explainability.gradcam import GradCAM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

predictor = DeepfakePredictor()
video_predictor = DeepfakeVideoPredictor(predictor=predictor)
gradcam = GradCAM(predictor=predictor)
GRADCAM_DIR = PROJECT_ROOT / 'outputs' / 'gradcam'
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEOS = {".mp4", ".mov", ".avi", ".mkv"}


@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):
    if filename not in {"style.css", "script.js"}:
        return jsonify({"error": "Not found"}), 404
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/health")
def health():
    return jsonify({
        "status": "running",
        "model": "LDFNet",
        "device": str(predictor.device)
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Please upload an image using the image field."}), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({"error": "No image selected."}), 400

    extension = Path(uploaded_file.filename).suffix.lower()

    if extension not in ALLOWED_IMAGES:
        return jsonify({"error": "Unsupported image format."}), 400

    temporary_path = Path(tempfile.gettempdir()) / (
        f"deepfake_{uuid.uuid4().hex}{extension}"
    )

    try:
        uploaded_file.save(temporary_path)

        with Image.open(temporary_path) as image:
            image.verify()

        result = predictor.predict(temporary_path)

        return jsonify({
            "success": True,
            "predicted_class": result["predicted_class"],
            "real_probability": result["real_probability"],
            "fake_probability": result["fake_probability"],
            "note": "Experimental model. Predictions are not validated for reliable real-world detection."
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    except Exception:
        app.logger.exception("Image prediction failed")
        return jsonify({"error": "Image prediction failed."}), 500

    finally:
        temporary_path.unlink(missing_ok=True)


@app.route("/predict-video", methods=["POST"])
def predict_video():
    if "video" not in request.files:
        return jsonify({"error": "Please upload a video using the video field."}), 400

    uploaded_file = request.files["video"]

    if not uploaded_file.filename:
        return jsonify({"error": "No video selected."}), 400

    extension = Path(uploaded_file.filename).suffix.lower()

    if extension not in ALLOWED_VIDEOS:
        return jsonify({"error": "Unsupported video format."}), 400

    temporary_path = Path(tempfile.gettempdir()) / (
        f"deepfake_{uuid.uuid4().hex}{extension}"
    )

    try:
        uploaded_file.save(temporary_path)

        result = video_predictor.predict(temporary_path)

        return jsonify({
            "success": True,
            **result
        })

    except (ValueError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception("Video prediction failed")
        return jsonify({"error": "Video prediction failed."}), 500

    finally:
        temporary_path.unlink(missing_ok=True)


@app.route("/explain", methods=["POST"])
def explain():
    if "image" not in request.files:
        return jsonify({"error": "Please upload an image."}), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({"error": "No image selected."}), 400

    extension = Path(uploaded_file.filename).suffix.lower()

    if extension not in ALLOWED_IMAGES:
        return jsonify({"error": "Unsupported image format."}), 400

    temporary_path = Path(tempfile.gettempdir()) / (
        f"deepfake_explain_{uuid.uuid4().hex}{extension}"
    )
    output_filename = f"gradcam_{uuid.uuid4().hex}.jpg"
    output_path = GRADCAM_DIR / output_filename

    try:
        uploaded_file.save(temporary_path)

        with Image.open(temporary_path) as image:
            image.verify()

        result = gradcam.generate(temporary_path, output_path)

        return jsonify({
            "success": True,
            "predicted_class": result["predicted_class"],
            "heatmap_url": f"/explanations/{output_filename}"
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The uploaded file is not a valid image."}), 400

    except Exception:
        app.logger.exception("Grad-CAM generation failed")
        return jsonify({"error": "Grad-CAM generation failed."}), 500

    finally:
        temporary_path.unlink(missing_ok=True)


@app.route("/explanations/<filename>")
def serve_explanation(filename):
    if not filename.startswith("gradcam_") or not filename.endswith(".jpg"):
        return jsonify({"error": "Not found"}), 404

    return send_from_directory(GRADCAM_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
