# Affect Companion — Desktop Prototype

A Tkinter application that watches your webcam, detects facial affect with
[LibreFace](https://github.com/ihp-lab/LibreFace), records your speech, and
sends the resulting transcript to an LLM in two forms: tagged with the
detected emotion, and untagged as a control.

## Requirements

- A webcam and a microphone
- Python (use the same version in a clean virtual/conda environment; LibreFace
  pins older versions of several packages, so a dedicated environment is
  strongly recommended)
- An **OpenAI-compatible API key** for audio transcription (Whisper) and one
  for a chat model (DeepSeek by default). Any OpenAI-compatible provider works.
- Optional: an NVIDIA GPU with CUDA for faster inference. The program
  auto-detects CUDA and falls back to CPU if it isn't available.

### Python packages

| Package | Purpose |
|---|---|
| `libreface` | Facial-expression and action-unit detection |
| `opencv-python` | Webcam capture and frame handling |
| `pyaudio` | Microphone recording |
| `lameenc` | MP3 encoding of the recording |
| `openai` | Transcription and chat API calls |
| `torch` | Device (CPU/CUDA) detection and LibreFace's model runtime |
| `Pillow` | Image handling (a compatibility patch for newer Pillow versions is already built into `main.py`) |

`tkinter`, `threading`, `json`, `uuid`, and the rest of the imports are part
of the Python standard library.

## Setup

1. **Create an environment**

   ```bash
   conda create -n affect python=3.10   # or: python -m venv venv
   conda activate affect
   ```

2. **Install LibreFace and its dependencies**

   ```bash
   pip install libreface
   ```

   > **Windows note:** if the `dlib` build fails, install it from conda-forge
   > first, then install LibreFace without re-resolving dependencies:
   >
   > ```bash
   > conda install -c conda-forge dlib
   > pip install libreface --no-deps
   > ```
   >
   > You will then need to install LibreFace's remaining dependencies by hand
   > if any are reported missing at runtime.

3. **Install the remaining packages**

   ```bash
   pip install opencv-python pyaudio lameenc openai
   ```

   - **PyAudio** on Linux needs PortAudio first: `sudo apt install portaudio19-dev`
   - **PyAudio** on macOS: `brew install portaudio`
   - **Tkinter** on Linux: `sudo apt install python3-tk` (bundled on Windows/macOS)

4. **(Optional) GPU acceleration** — replace the default PyTorch build with a
   CUDA build matching your driver. Pick the right command for your setup at
   <https://pytorch.org/get-started/locally/>. Make sure `torchvision` is
   installed at the version paired with your `torch` version, or LibreFace may
   fail to import.

5. **Add the reading scripts** — place your script files at
   `./extras/1.txt`, `./extras/2.txt`, and `./extras/3.txt`. These populate the
   "Open Script Window" viewer.

6. **Run it**

   ```bash
   python main.py
   ```

   The first analysis downloads LibreFace's model weights to
   `./libreface_weights/`, which can take a little while. Progress output is
   written to `download_log.txt` rather than the console.

## First use

1. Click **Model Selector** and add a key for each service:
   *Audio Transcription Model* (e.g. `whisper-1`) and *Prompt Processing
   Model* (e.g. `deepseek-v4-flash`). Saving a key activates it immediately.
   Model name and base URL are optional; leave them blank for the defaults.
2. Click **Filter Emotions** and choose which detected emotions should stop a
   recording automatically.
3. Click **Start Camera**, then **Start Recording**, and speak. When a
   selected emotion is sustained, recording stops and the transcript is sent
   to the model.
4. Use **Open Chat** and **Control Logs** to view the tagged and untagged
   conversations side by side.

Use the **EN / ES** buttons in the Settings window to switch language. The
Settings window updates immediately; other open windows pick up the change
the next time they are opened.

## Files created at runtime

| Path | Contents |
|---|---|
| `./extras/*.txt` | Saved API keys (plain text: key, model, base URL), plus `language.txt` |
| `./logs/` | `chat.txt`, `control_logs.txt`, `prompts.txt`, `responses.txt` |
| `./libreface_weights/` | Downloaded model weights |
| `download_log.txt` | Download/progress output and stderr |
| `recording.mp3`, `./libreface_frames/`, `./libreface_temp/` | Temporary working files, deleted on exit |

## Security note

API keys are stored **unencrypted** in `./extras`. Only add keys that belong to
you, and don't commit that folder to version control.

## Troubleshooting

- **Nothing happens / no console output** — check `download_log.txt`; stderr is
  redirected there on purpose (it avoids a console-handle error on some Windows
  setups).
- **Recording never stops automatically** — the detected emotion must be one
  you selected under *Filter Emotions*, and must be held for about a second.
  Use *Debug: Override Emotion* to test that path without making the
  expression yourself.
