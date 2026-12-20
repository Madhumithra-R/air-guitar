# 🎸 Air Guitar

An Iron Man style air guitar you play with your hands and a webcam.
Built with 🐍 Python, ✋ MediaPipe, 👁️ OpenCV and 🔊 pygame.

- 🤚 **Left hand:** pinch and drag to draw a guitar string, then sweep a fingertip across it to pluck.
- 🥁 **Right hand:** tap downward in the air for drums (high = 🎩 hi-hat, middle = 🪘 snare, low = 🦶 kick).
- 🔁 **Loops:** press `R` to record, `R` to stop, `P` to play or pause, `X` to clear.
- 🎵 **Sound:** generated in code with the Karplus-Strong algorithm. No audio files.

## 🛠️ Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (Mac: source .venv/bin/activate)
pip install -r requirements.txt
python air_guitar_v2.py
```

📌 Requires Python 3.11.

## ⌨️ Keys

| Key | Action |
|-----|--------|
| 🧹 `C` | Clear strings |
| ↩️ `U` | Undo last string |
| ⏺️ `R` | Record / stop recording |
| ▶️ `P` | Loop play / pause |
| ❌ `X` | Clear loop |
| 🌙 `B` | Toggle dark video |
| 🚪 `Q` | Quit |

## 🙏 Credits

💡 Inspired by [sbgowtham's iron-man-air-guitar](https://github.com/sbgowtham/iron-man-air-guitar). This version adds 🥁 drums, 🔁 loop recording, and ✨ particle sparks, and is built from scratch.
