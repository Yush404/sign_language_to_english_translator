import threading
import cv2
from flask import Flask, Response, jsonify, render_template, request

from sign_detector import SignDetector

# ── App setup ────────────────────────────────────────────────────────────────
app      = Flask(__name__)
detector = SignDetector()

# Shared state – accessed from both the streaming thread and Flask routes
_latest: dict = {"letter": "", "confidence": 0, "word": "", "sentence": ""}
_lock          = threading.Lock()
_camera        = None
_cam_lock      = threading.Lock()


# ── Camera helpers ────────────────────────────────────────────────────────────

def _open_camera() -> cv2.VideoCapture:
    """Open the default webcam with a sensible resolution."""
    global _camera
    if _camera is None or not _camera.isOpened():
        _camera = cv2.VideoCapture(0)
        _camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        _camera.set(cv2.CAP_PROP_FPS,          30)
    return _camera


# ── MJPEG stream generator ────────────────────────────────────────────────────

def _generate_frames():
    """
    Infinite generator that yields MJPEG frames.
    Each frame is:
      1. Captured from the webcam
      2. Flipped (mirror effect, more natural for the user)
      3. Processed by SignDetector (landmarks drawn in-place)
      4. Annotated with a HUD overlay
      5. JPEG-encoded and yielded
    """
    cam = _open_camera()

    while True:
        with _cam_lock:
            ok, frame = cam.read()
        if not ok:
            break

        # Mirror so the user's right hand appears on the right side
        frame = cv2.flip(frame, 1)

        # ── Run detection (mutates frame with landmark drawing) ───────────
        result = detector.detect(frame)

        with _lock:
            _latest.update(result)

        # ── HUD overlay ───────────────────────────────────────────────────
        h, w = frame.shape[:2]
        letter = result["letter"]
        conf   = result["confidence"]

        # Semi-transparent bottom bar
        bar    = frame.copy()
        cv2.rectangle(bar, (0, h - 70), (w, h), (10, 10, 30), -1)
        cv2.addWeighted(bar, 0.55, frame, 0.45, 0, frame)

        if letter:
            cv2.putText(frame, letter,
                        (w // 2 - 20, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (120, 200, 255), 3,
                        cv2.LINE_AA)
            cv2.putText(frame, f"Confidence: {conf}%",
                        (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1,
                        cv2.LINE_AA)
        else:
            cv2.putText(frame, "Show a sign to the camera...",
                        (10, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 140, 200), 2,
                        cv2.LINE_AA)

        # ── JPEG encode ───────────────────────────────────────────────────
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buf.tobytes()
            + b"\r\n"
        )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint consumed by the <img> tag in index.html."""
    return Response(
        _generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/get_prediction")
def get_prediction():
    """Return the latest detection result as JSON (polled by JavaScript)."""
    with _lock:
        return jsonify(_latest.copy())


@app.route("/action", methods=["POST"])
def action():
    """
    Handle word-builder actions triggered by UI buttons or keyboard.

    Expected JSON body:
        { "action": "add" | "space" | "backspace" | "clear",
          "letter": "<letter>"   (only for "add") }
    """
    data = request.get_json(silent=True) or {}
    act  = data.get("action", "")

    if act == "add":
        detector.add_letter(data.get("letter", ""))
    elif act == "space":
        detector.add_space()
    elif act == "backspace":
        detector.backspace()
    elif act == "clear":
        detector.clear_all()

    return jsonify({
        "word":     detector.word,
        "sentence": " ".join(detector.sentence_words),
    })


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 52)
    print("  🤟  Sign Language → English Translator")
    print("=" * 52)
    print("  📷  Make sure your webcam is connected.")
    print("  🌐  Open in browser:  http://127.0.0.1:5000")
    print("  🛑  Press Ctrl + C to stop.\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
