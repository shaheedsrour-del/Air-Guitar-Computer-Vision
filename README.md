# 🎸 Air Guitar – Computer Vision

Play a virtual guitar with your bare hands. No instrument needed, just a camera.

The project has **two versions** that work the same way:

| Version | Runs on | Start with |
|---|---|---|
| **Desktop** (Python) | Windows / macOS / Linux + webcam | `main.py` |
| **Web / Phone** (PWA) | Any modern phone or laptop browser | `index.html` |

👉 **Try the phone version:** https://shaheedsrour-del.github.io/Air-Guitar-Computer-Vision/

## 🖐️ How to Play

1. Pinch your thumb and index finger together on **both hands**.
2. Pull your hands apart, then let go to **lock a string**. Longer strings sound lower.
3. Move a finger across the string to **play it**.

Stand back so both hands are visible to the camera. All video is processed on your device and is never uploaded.

## ✨ Features

- Real-time hand tracking with MediaPipe
- Create virtual guitar strings with a pinch gesture
- Pluck detection using any finger (strumming works too)
- Realistic string sound generated in real time (Karplus-Strong synthesis)
- Scale snapping to stay in tune
- Skeleton overlay, fullscreen mode, and photo capture
- Phone version is installable and works offline after the first visit

## 🛠️ Technologies Used

- **Desktop:** Python, MediaPipe, OpenCV, Pygame, NumPy
- **Web:** JavaScript, MediaPipe Tasks Vision (WebAssembly), Web Audio, Service Worker (PWA)

## ⚙️ Desktop Installation

Requirements: Python 3.10–3.12 and a webcam.

```bash
git clone https://github.com/shaheedsrour-del/Air-Guitar-Computer-Vision.git
cd Air-Guitar-Computer-Vision

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

## ▶️ Run

```bash
python main.py
```

On Windows you can also double-click `run.bat` (it uses the `.venv` folder created above).

> The first run downloads the MediaPipe hand model (`hand_landmarker.task`) automatically, so an internet connection is needed once.

## 🎮 Desktop Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `C` | Clear all strings |
| `S` | Switch musical scale |
| `H` | Show / hide hand skeleton |
| `F` | Toggle fullscreen |
| `P` | Save a photo |

## 📱 Web / Phone Version

The browser version needs HTTPS to use the camera, so open the hosted link above (GitHub Pages).
To test locally instead, run a local server in the project folder:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000`. On the page, use the on-screen buttons: Clear, Scale, Skeleton, Photo, Fullscreen.

## 📁 Project Structure

```
├── main.py                  # Desktop app
├── requirements.txt         # Desktop dependencies
├── run.bat                  # Windows launcher
├── index.html               # Web app page
├── app.js, engine.js        # Web app logic and audio/string engine
├── style.css                # Web app styles
├── sw.js                    # Service worker (offline support)
├── manifest.webmanifest     # PWA settings
├── icons/                   # App icons
├── models/                  # Hand model for the web app
├── vendor/                  # MediaPipe Tasks Vision (JS + WASM)
└── LICENSE-mediapipe.txt    # MediaPipe license (Apache 2.0)
```

## 🚀 Future Improvements

- Improve hand-tracking accuracy
- Add more musical scales
- Improve sound quality
- Publish an Android version

## 🙏 Credits

Hand tracking by [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache License 2.0).
