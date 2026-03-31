
from flask import Flask, request, render_template, send_file, jsonify
from ultralytics import YOLO
import cv2, os
from datetime import datetime

app = Flask(__name__)
model = YOLO("best.pt")

UPLOAD_FOLDER = "/content/shoplifting-web/uploads"
OUTPUT_FOLDER = "/content/shoplifting-web/outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "video" not in request.files:
        return jsonify({"error": "No video uploaded!"}), 400
    
    video = request.files["video"]
    timestamp = datetime.now().strftime("%H%M%S")
    input_path = os.path.join(UPLOAD_FOLDER, f"input_{timestamp}.mp4")
    video.save(input_path)

    # --- STRICTOR DETECTION LOGIC ---
    results = model.predict(
        source=input_path,
        conf=0.75,   # 🔥 INCREASED: Ignore low-confidence guesses
        stream=True,
        verbose=False
    )

    shoplifting_count = 0
    consecutive_hits = 0
    total_frames_processed = 0
    frame_skip = 2 

    for i, r in enumerate(results):
        total_frames_processed += 1
        if i % frame_skip != 0:
            continue

        detected_this_frame = False
        if len(r.boxes) > 0:
            for box in r.boxes:
                label = model.names[int(box.cls[0])]
                # Double check label and high confidence
                if label == "Shoplifting" and box.conf[0] > 0.75:
                    detected_this_frame = True
                    break
        
        # --- TEMPORAL FILTERING ---
        if detected_this_frame:
            consecutive_hits += 1
        else:
            consecutive_hits = 0 # Reset if the AI loses the target

        # Only count it as a real shoplifting frame if it persists for 3+ cycles
        if consecutive_hits >= 3:
            shoplifting_count += 1

    # --- FINAL DECISION ---
    # Higher threshold ensures random glitches don't trigger the alarm
    threshold = 60
    if shoplifting_count >= threshold:
        verdict = "🚨 SHOPLIFTING DETECTED!"
    else:
        verdict = "✅ NO SHOPLIFTING"

    return jsonify({
        "verdict": verdict,
        "shoplifting_count": shoplifting_count,
        "total_frames": total_frames_processed,
        "status": "Success",
        "timestamp": timestamp
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
