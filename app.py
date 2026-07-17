# app.py (FULLY FIXED)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'     # Hide TensorFlow INFO/WARN logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"    # Avoid CPU warnings

from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
import uuid
import requests
from pathlib import Path

# ---------------------------------
# ENVIRONMENT VARIABLES
# ---------------------------------
load_dotenv()

# CORRECT — use variable names, NOT API keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in environment variables!")

if not OPENAI_API_KEY:
    print("⚠ Warning: OPENAI_API_KEY missing — voice features will not work.")

# Gemini Setup
genai.configure(api_key=GEMINI_API_KEY)
chat_model = genai.GenerativeModel("gemini-2.0-flash")

# ---------------------------------
# FLASK APP
# ---------------------------------
app = Flask(__name__)

# ---------------------------------
# LOAD ML MODEL
# ---------------------------------
MODEL_PATH = "crop_disease_model.h5"

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

# Load without training config
model = load_model(MODEL_PATH, compile=False)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

UPLOAD_FOLDER = Path("static/uploads")
TTS_FOLDER = Path("static/tts")

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
TTS_FOLDER.mkdir(parents=True, exist_ok=True)

# ---------------------------------
# CLASS LABELS & TREATMENTS
# ---------------------------------
class_labels = [
    'Pepper_bell__Bacterial_spot',
    'Pepper_bell__healthy',
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot',
    'Tomato_Tomato_YellowLeaf_Curl_Virus',
    'Tomato__Tomato_mosaic_virus',
    'Tomato_healthy'
]

treatments = {
    'Pepper_bell__Bacterial_spot': 'Spray copper-based bactericides; avoid overhead watering.',
    'Pepper_bell__healthy': 'No action needed! Your crop is healthy. 🪴',
    'Tomato_Bacterial_spot': 'Use copper fungicide and remove affected leaves.',
    'Tomato_Early_blight': 'Apply chlorothalonil fungicides; rotate crops yearly.',
    'Tomato_Late_blight': 'Use mancozeb or copper sprays; remove infected plants immediately.',
    'Tomato_Leaf_Mold': 'Ensure airflow; apply fungicide like chlorothalonil.',
    'Tomato_Septoria_leaf_spot': 'Remove infected leaves and apply copper spray.',
    'Tomato_Spider_mites_Two_spotted_spider_mite': 'Use neem oil or miticide; increase humidity.',
    'Tomato__Target_Spot': 'Apply fungicides and improve drainage.',
    'Tomato_Tomato_YellowLeaf_Curl_Virus': 'Control whiteflies; remove infected plants.',
    'Tomato__Tomato_mosaic_virus': 'Disinfect tools and avoid touching healthy plants.',
    'Tomato_healthy': 'Your tomato plant is healthy! 🌿'
}

# ---------------------------------
# HOME PAGE
# ---------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------------------------
# IMAGE PREDICTION
# ---------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    safe_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = UPLOAD_FOLDER / safe_name
    file.save(file_path)

    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    pred_index = int(np.argmax(preds[0]))
    disease = class_labels[pred_index]
    confidence = round(float(np.max(preds[0])) * 100, 2)
    solution = treatments.get(disease, "No solution available.")

    return jsonify({
        "disease": disease,
        "confidence": confidence,
        "solution": solution
    })

# ---------------------------------
# GEMINI CHAT
# ---------------------------------
@app.route("/chat", methods=["POST"])
def chat():
    user_msg = (request.json or {}).get("message", "").strip()
    if not user_msg:
        return jsonify({"reply": "Please enter a message."})

    try:
        response = chat_model.generate_content(user_msg)
        reply = getattr(response, "text", "") or str(response)
    except Exception as e:
        print("Gemini Error:", e)
        reply = "⚠ AI is not responding right now."

    return jsonify({"reply": reply})

# ---------------------------------
# SPEECH-TO-TEXT (Whisper)
# ---------------------------------
@app.route("/transcribe", methods=["POST"])
def transcribe():
    if not OPENAI_API_KEY:
        return jsonify({"error": "Voice features disabled"}), 500

    audio = request.files.get("file")
    if not audio:
        return jsonify({"error": "No audio uploaded"}), 400

    uid = uuid.uuid4().hex
    temp_path = UPLOAD_FOLDER / f"{uid}.webm"
    audio.save(temp_path)

    try:
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
        files = {"file": (temp_path.name, open(temp_path, "rb"), "audio/webm")}
        data = {"model": "whisper-1"}

        resp = requests.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers=headers,
            files=files,
            data=data,
            timeout=120
        )
        resp.raise_for_status()
        transcript = resp.json().get("text", "")
    except Exception as e:
        print("STT Error:", e)
        return jsonify({"error": "Transcription failed"}), 500
    finally:
        temp_path.unlink(missing_ok=True)

    return jsonify({"transcript": transcript})

# ---------------------------------
# TEXT-TO-SPEECH (OpenAI)
# ---------------------------------
@app.route("/speak", methods=["POST"])
def speak():
    if not OPENAI_API_KEY:
        return jsonify({"error": "Voice features disabled"}), 500

    text = (request.json or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400

    uid = uuid.uuid4().hex
    out_file = TTS_FOLDER / f"tts_{uid}.mp3"

    try:
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "audio/mpeg"
        }
        payload = {
            "model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "input": text
        }

        resp = requests.post(
            "https://api.openai.com/v1/audio/speech",
            headers=headers,
            json=payload,
            timeout=60
        )
        resp.raise_for_status()

        with open(out_file, "wb") as f:
            f.write(resp.content)

        return jsonify({"audio_url": f"/static/tts/{out_file.name}"})
    except Exception as e:
        print("TTS Error:", e)
        return jsonify({"error": "TTS failed"}), 500

# ---------------------------------
# RUN FLASK
# ---------------------------------
if __name__ == "__main__":
    app.run(debug=True)
