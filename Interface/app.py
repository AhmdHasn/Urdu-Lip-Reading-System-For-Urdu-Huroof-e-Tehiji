import os
import uuid
import torch
import torch.nn.functional as F

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from model import load_model
from preprocessing import preprocess_video


app = Flask(__name__)

# Configuration
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

CHECKPOINT_PATH = (
    r"C:\Users\HP\Desktop\Final Year Project"
    r"\MODEL_OUTPUTS\3DcnnBilstm_savedmodels"
    r"\run_002_finetune_best.pth"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading Urdu Lip Reading Model...")

model, checkpoint = load_model(CHECKPOINT_PATH, DEVICE)

CLASS_MAPPING = checkpoint["class_mapping"]
VISEME_MAPPING = checkpoint["viseme_mapping"]

print("Model loaded on:", DEVICE)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_viseme_name(character):
    for group, characters in VISEME_MAPPING.items():
        if character in characters:
            return group
    return "Unknown"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    video_path = None

    try:
        if "video" not in request.files:
            return jsonify({"error": "Please upload a video."}), 400

        file = request.files["video"]

        if file.filename == "":
            return jsonify({"error": "No video selected."}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported video format."}), 400

        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"

        video_path = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(video_path)

        # Preprocessing
        frames = preprocess_video(video_path)

        # Tensor: [1, T, 1, 112, 112]
        video_tensor = torch.from_numpy(frames).unsqueeze(0).to(DEVICE)

        lengths = torch.tensor([len(frames)])

        # Model inference
        with torch.inference_mode():
            char_logits, viseme_logits = model(
                video_tensor,
                lengths
            )

            char_probs = F.softmax(char_logits, dim=1)[0]
            viseme_probs = F.softmax(viseme_logits, dim=1)[0]

        # Character predictions
        top_values, top_indices = torch.topk(
            char_probs, k=5
        )

        top5 = []

        for probability, index in zip(top_values, top_indices):
            character = CLASS_MAPPING[int(index.item())]

            top5.append({
                "character": character,
                "confidence": round(probability.item() * 100, 2)
            })

        # Best character
        best_character = top5[0]["character"]

        # Best viseme
        viseme_index = int(torch.argmax(viseme_probs).item())
        viseme_name = list(VISEME_MAPPING.keys())[viseme_index]

        viseme_confidence = round(
            viseme_probs[viseme_index].item() * 100, 2
        )

        return jsonify({
            "success": True,
            "prediction": best_character,
            "character_confidence": top5[0]["confidence"],
            "viseme": viseme_name,
            "viseme_confidence": viseme_confidence,
            "frames_processed": len(frames),
            "top5": top5,
            "device": str(DEVICE)
        })

    except Exception as error:
        print("Prediction Error:", str(error))
        return jsonify({"error": str(error)}), 500

    finally:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "Video size must be below 100 MB."}), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )