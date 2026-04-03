# 🤟 Sign Language → English Translator

### Real-time ASL fingerspelling recogniser · MediaPipe + OpenCV + Flask

---

## What this project does

Your webcam captures video in real time.  
**MediaPipe** detects your hand and 21 3-D landmarks on it.  
A rule-based classifier maps those landmark positions to **ASL letters A–Z**.  
The detected letter appears in a browser-based UI where you can **build words and sentences** without touching the keyboard.

---

## Prerequisites

| Requirement           | Notes                                     |
| --------------------- | ----------------------------------------- |
| **Python 3.8 – 3.11** | mediapipe may not support Python 3.12 yet |
| **pip**               | comes with Python                         |
| **A working webcam**  | built-in laptop cam is fine               |
| **Good lighting**     | bright, even light helps accuracy         |

---

## Step-by-step setup (for beginners)

### Step 1 – Get Python

Download from https://www.python.org/downloads/  
✅ During install, tick **"Add Python to PATH"**

Verify it works:

```
python --version
```

You should see something like `Python 3.10.x`.

---

### Step 2 – Download / copy the project files

Your project folder should look like this:

```
sign_language_translator/
├── app.py
├── sign_detector.py
├── requirements.txt
├── README.md
└── templates/
    └── index.html
```

---

### Step 3 – (Optional but recommended) Create a virtual environment

A virtual environment keeps these packages separate from the rest of your system.

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

Your terminal prompt will change to show `(venv)` when the environment is active.

---

### Step 4 – Install the dependencies

```bash
pip install -r requirements.txt
```

This installs:

- **Flask** – the web server
- **opencv-python** – webcam access and image processing
- **mediapipe** – Google's hand tracking library
- **numpy** – numerical arrays (used by mediapipe)

Installation takes 1–3 minutes depending on your connection.

---

### Step 5 – Run the app

```bash
python app.py
```

You will see:

```
====================================================
  🤟  Sign Language → English Translator
====================================================
  📷  Make sure your webcam is connected.
  🌐  Open in browser:  http://127.0.0.1:5000
  🛑  Press Ctrl + C to stop.
```

---

### Step 6 – Open your browser

Navigate to: **http://127.0.0.1:5000**

You should see the live camera feed on the left, and the control panel on the right.

---

## How to use the app

### 1. Show a sign

Hold your hand in front of the camera and form an ASL letter.  
Keep your hand **centred** in the frame, **steady** for ~1 second.

### 2. Add the letter to your word

Once the confidence bar is high (≥ 65%), click **"✋ Add Letter to Word"**  
or press **Enter** on your keyboard.

### 3. Build words and sentences

| Button / Key       | Action                                 |
| ------------------ | -------------------------------------- |
| Add Letter / Enter | Append detected letter to current word |
| Space ␣ / Spacebar | Finish current word, start a new one   |
| ⌫ Back / Backspace | Delete last character                  |
| ✕ Clear            | Clear everything                       |

---

## Supported letters

| Static (accurate)                             | Dynamic (approximated)          |
| --------------------------------------------- | ------------------------------- |
| A B C D E F G H I K L M N O P R S T U V W X Y | J (shown as I) · Z (shown as S) |

J and Z require motion (tracing a path); they are static approximations here.

---

## Tips for better accuracy

- **Lighting** – face a window or use a desk lamp pointing at your hand
- **Background** – a plain wall (white/grey) works best
- **Distance** – keep your hand 30–60 cm from the camera
- **Angle** – face the camera front-on, not from the side
- **Steady** – hold each sign still until the confidence bar fills

---

## Troubleshooting

### Camera not showing / black screen

- Make sure no other app is using the camera (e.g., Zoom, Teams)
- On Windows: check camera permissions in Settings → Privacy → Camera
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in `app.py` if you have multiple cameras

### `ModuleNotFoundError: No module named 'mediapipe'`

- Make sure you are in the virtual environment (`venv\Scripts\activate` on Windows)
- Re-run `pip install -r requirements.txt`

### `pip install` fails on mediapipe

- Ensure Python is 3.8 – 3.11
- Try `pip install --upgrade pip` then install again
- On macOS with M1/M2: `pip install mediapipe` should work from mediapipe ≥ 0.10

### Letters are inaccurate

- Improve lighting
- Try the other hand if results are flipped
- Hold signs closer to camera
- Rule-based detection has limitations – consider training a custom ML model for production

---

## Project structure explained

```
app.py            Web server. Manages camera thread, streams MJPEG video,
                  exposes JSON API for the browser JavaScript.

sign_detector.py  All the sign recognition logic lives here.
                  MediaPipe → landmarks → finger states → letter rule table.

templates/
  index.html      The browser UI: camera feed, detected letter, word builder,
                  ASL reference grid. Pure HTML + CSS + vanilla JavaScript.

requirements.txt  One-line pip install list.
```

---

## How to extend this project (next steps)

1. **Train an ML model** – collect landmark data per letter, train a Random Forest or neural network with scikit-learn or TensorFlow Lite.
2. **Add word prediction** – integrate a dictionary/n-gram model so partial signs auto-complete to words.
3. **Text-to-speech** – use `pyttsx3` or the Web Speech API to speak the sentence aloud.
4. **Deploy online** – package with gunicorn + nginx and host on a cloud VM.
5. **Full ASL sentences** – go beyond fingerspelling and detect whole ASL signs (requires a larger dataset).

---

## License

Free to use for learning and personal projects.
