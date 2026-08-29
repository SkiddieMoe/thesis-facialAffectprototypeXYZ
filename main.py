# sys.stderr is redirected to a real file BEFORE any other imports. Both
# torch.hub and gdown (used internally by LibreFace to fetch its own
# checkpoints and the ImageNet-pretrained backbones it builds on) print
# download progress via sys.stderr — and in some Windows terminal/network-
# drive setups, that write itself fails with OSError: [WinError 6] The
# handle is invalid, crashing the whole camera thread on first use. A plain
# file handle can't have that problem, so this sidesteps it entirely.
import sys
sys.stderr = open("download_log.txt", "w", encoding="utf-8", errors="replace")

import tkinter as tk
import threading
import time
import cv2 as cv
import pyaudio as pa
import lameenc
import os
import shutil
import json
import datetime
import uuid
import traceback
from tkinter import messagebox, simpledialog
from openai import OpenAI

# LibreFace's own bundled alignment code (detect_mediapipe_image.py) still
# references PIL.Image.ANTIALIAS directly — deprecated since Pillow 9.1 and
# REMOVED entirely in Pillow 10.0+ (replaced by Image.Resampling.LANCZOS).
# Adding it back as a harmless alias here avoids needing to downgrade
# Pillow, which could conflict with other dependencies (torchvision,
# matplotlib, etc.) that want a current version. Must happen before
# libreface's own code ever calls Image.resize(..., Image.ANTIALIAS) —
# placed before the import for safety, though the actual failure point is
# a later function call, not libreface's own import-time code.
from PIL import Image as _PILImage
if not hasattr(_PILImage, "ANTIALIAS"):
    _PILImage.ANTIALIAS = _PILImage.Resampling.LANCZOS

import libreface

# ── Language / translations ─────────────────────────────────────────────────
# Persisted choice lives in ./extras/language.txt (same folder as API keys).
# Tkinter widgets can't re-render their own text live once created, so a
# language change rebuilds the Settings window in place immediately, but
# OTHER already-open windows (Chat, Model Selector, etc.) pick up the new
# language only the next time they're opened — closing and reopening one
# is enough, no full app restart needed.
TRANSLATIONS = {
    "en": {
        "settings_title": "Settings",
        "btn_open_chat": "Open Chat",
        "btn_control_logs": "Control Logs",
        "btn_script_window": "Open Script Window",
        "btn_filter_emotions": "Filter Emotions",
        "btn_model_selector": "Model Selector",
        "btn_debug_override": "Debug: Override Emotion",
        "btn_start_camera": "📷 Start Camera",
        "btn_stop_camera": "📷 Stop Camera",
        "camera_off": "Camera: off",
        "camera_running": "Camera: running…",
        "btn_start_recording": "🎙 Start Recording",
        "btn_stop_recording": "⏹ Stop Recording",
        "status_idle": "Status: idle",
        "status_recording": "Status: recording…",
        "status_start_camera_first": "Status: start the camera first",
        "status_stopped_processing": "Status: stopped — processing…",
        "detected_emotion": "Detected emotion: {emo}",
        "recording_stops_on": "Recording stops on: {emotions}",
        "nothing_selected": "nothing selected",
        "language_label": "Language:",
        "no_ai_key_error": "No AI API key selected. Add one from the Model Selector window.",
        "no_transcription_key_error": "No Audio Transcription Model API key selected. Add one from the Model Selector window.",

        "reading_guide_title": "Reading Guide",
        "reading_guide_header": "Reading Guide",
        "guide_btn": "Guide {n}",
        "file_not_found": "[File not found: {path}]",
        "error_reading_file": "[Error reading file: {e}]",

        "filter_title": "Filter Emotions",
        "filter_header": "Stop recording on:",
        "filter_subtext": "Select which detected emotions should\nend the current recording.",
        "btn_all": "All",
        "btn_none": "None",

        "debug_title": "Debug: Override Emotion",
        "debug_header": "Override Emotion",
        "debug_desc": "Manually sets the detected emotion, regardless of\ncamera state. If the camera is running, the next real\ndetection will overwrite this shortly after.",
        "debug_set_to": "Set to '{emo}'.",

        "chat_title": "Chat",
        "chat_header": "Chat with AI",
        "chat_desc": "Your detected emotion is tagged onto each message automatically. Every message also appears in Control Logs, untagged, at the same time.",
        "btn_send": "Send",
        "waiting_for_response": "Waiting for response…",
        "you_label": "You",
        "ai_label": "AI",

        "control_logs_title": "Control Logs",
        "control_logs_header": "Control Logs",
        "control_logs_desc": "Prompts are sent as-is — no detected emotion is attached. Every message also appears in Chat, tagged, at the same time.",

        "model_selector_title": "Model Selector",
        "model_selector_header": "Model Selector",
        "model_selector_desc": "Keys are saved locally as plain-text files in ./extras.\nOnly add API keys that belong to you. Each key can be paired\nwith whatever model you want to use it with.",
        "add_new_key": "Add a new key",
        "service_label": "Service:",
        "svc_openai": "Audio Transcription Model",
        "svc_deepseek": "Prompt Processing Model",
        "file_name_label": "File name:",
        "api_key_label": "API key:",
        "show_key": "Show key",
        "model_label": "Model:",
        "base_url_label": "Base URL:",
        "own_api_key": "This is my own API key",
        "btn_save_key": "Save Key",
        "leave_blank_default": "Leave blank for default: {model}",
        "openai_base_hint": "Leave blank for OpenAI's default endpoint. Point this at any OpenAI-compatible API (e.g. Groq) to use a model from another provider.",
        "deepseek_base_hint": "Leave blank for default: {url}. Point this at any OpenAI-compatible API to use a model from another provider instead.",
        "confirm_own_key": "Please confirm this is your own API key.",
        "enter_file_name": "Please enter a file name.",
        "enter_api_key": "Please enter an API key.",
        "invalid_file_name": "Invalid file name.",
        "overwrite_title": "Overwrite?",
        "overwrite_msg": "'{filename}' already exists. Overwrite it?",
        "could_not_save": "Could not save key: {e}",
        "saved_and_activated": "Saved and activated '{filename}' (model: {model}, base URL: {url}).",
        "openai_keys_heading": "Audio Transcription Model keys",
        "deepseek_keys_heading": "Prompt Processing Model keys",
        "active_marker": "  (active)",
        "custom_endpoint_marker": "  [custom endpoint]",
        "btn_activate_selected": "Activate Selected Model",
        "btn_edit_model_url": "Edit Model & URL",
        "now_using_openai": "Now using '{fn}' for Audio Transcription (model: {model}).",
        "now_using_deepseek": "Now using '{fn}' for Prompt Processing (model: {model}).",
        "could_not_load": "Could not load '{fn}': {e}",
        "edit_model_dialog_title": "Edit Model",
        "edit_model_dialog_msg": "Model for '{fn}':",
        "edit_base_url_dialog_title": "Edit Base URL",
        "edit_base_url_openai_msg": "Base URL for '{fn}' — leave blank for OpenAI's default endpoint, or point at any OpenAI-compatible API to use another provider's model:",
        "edit_base_url_deepseek_msg": "Base URL for '{fn}' — leave blank for {url}, or point at any OpenAI-compatible API to use another provider's model:",
        "updated_active_key": "Updated active key '{fn}' — model: {model}, base URL: {url}.",
        "updated_key": "Updated '{fn}' — model: {model}, base URL: {url}.",
        "default_word": "default",

        "emotions": {
            "angry": "Angry", "contempt": "Contempt", "disgust": "Disgust", "fear": "Fear",
            "happy": "Happy", "neutral": "Neutral", "sad": "Sad", "surprise": "Surprise",
        },
    },
    "es": {
        "settings_title": "Configuración",
        "btn_open_chat": "Abrir Chat",
        "btn_control_logs": "Chat de Control",
        "btn_script_window": "Abrir Ventana de Guion",
        "btn_filter_emotions": "Filtrar Emociones",
        "btn_model_selector": "Selector de Modelos",
        "btn_debug_override": "Depuración: Anular Emoción",
        "btn_start_camera": "📷 Iniciar Cámara",
        "btn_stop_camera": "📷 Detener Cámara",
        "camera_off": "Cámara: apagada",
        "camera_running": "Cámara: en funcionamiento…",
        "btn_start_recording": "🎙 Comenzar a Grabar",
        "btn_stop_recording": "⏹ Detener Grabación",
        "status_idle": "Estado: inactivo",
        "status_recording": "Estado: grabando…",
        "status_start_camera_first": "Estado: inicia la cámara primero",
        "status_stopped_processing": "Estado: detenido — procesando…",
        "detected_emotion": "Emoción detectada: {emo}",
        "recording_stops_on": "La grabación se detiene con: {emotions}",
        "nothing_selected": "nada seleccionado",
        "language_label": "Idioma:",
        "no_ai_key_error": "No se ha seleccionado ninguna clave de API de IA. Añade una desde la ventana Selector de Modelos.",
        "no_transcription_key_error": "No se ha seleccionado ninguna clave de API del Modelo de Transcripción de Audio. Añade una desde la ventana Selector de Modelos.",

        "reading_guide_title": "Guion de Lectura",
        "reading_guide_header": "Guion de Lectura",
        "guide_btn": "Guion {n}",
        "file_not_found": "[Archivo no encontrado: {path}]",
        "error_reading_file": "[Error al leer el archivo: {e}]",

        "filter_title": "Filtrar Emociones",
        "filter_header": "Detener grabación con:",
        "filter_subtext": "Selecciona qué emociones detectadas\ndeben finalizar la grabación actual.",
        "btn_all": "Todas",
        "btn_none": "Ninguna",

        "debug_title": "Depuración: Anular Emoción",
        "debug_header": "Anular Emoción",
        "debug_desc": "Establece manualmente la emoción detectada, independientemente\ndel estado de la cámara. Si la cámara está activa, la próxima\ndetección real la sobrescribirá poco después.",
        "debug_set_to": "Establecido en '{emo}'.",

        "chat_title": "Chat",
        "chat_header": "Chat con la IA",
        "chat_desc": "Tu emoción detectada se etiqueta automáticamente en cada mensaje. Cada mensaje también aparece en Registros de Control, sin etiquetar, al mismo tiempo.",
        "btn_send": "Enviar",
        "waiting_for_response": "Esperando respuesta…",
        "you_label": "Tú",
        "ai_label": "IA",

        "control_logs_title": "Registros de Control",
        "control_logs_header": "Registros de Control",
        "control_logs_desc": "Las instrucciones se envían tal cual — no se adjunta ninguna emoción detectada. Cada mensaje también aparece en Chat, etiquetado, al mismo tiempo.",

        "model_selector_title": "Selector de Modelos",
        "model_selector_header": "Selector de Modelos",
        "model_selector_desc": "Las claves se guardan localmente como archivos de texto en ./extras.\nAñade solo claves de API que te pertenezcan. Cada clave puede\nasociarse con el modelo que prefieras usar.",
        "add_new_key": "Añadir una nueva clave",
        "service_label": "Servicio:",
        "svc_openai": "Modelo de Transcripción de Audio",
        "svc_deepseek": "Modelo de Procesamiento de Prompts",
        "file_name_label": "Nombre de archivo:",
        "api_key_label": "Clave de API:",
        "show_key": "Mostrar clave",
        "model_label": "Modelo:",
        "base_url_label": "URL Base:",
        "own_api_key": "Esta es mi propia clave de API",
        "btn_save_key": "Guardar Clave",
        "leave_blank_default": "Dejar en blanco para el predeterminado: {model}",
        "openai_base_hint": "Dejar en blanco para el endpoint predeterminado de OpenAI. Apunta esto a cualquier API compatible con OpenAI (p. ej. Groq) para usar un modelo de otro proveedor.",
        "deepseek_base_hint": "Dejar en blanco para el predeterminado: {url}. Apunta esto a cualquier API compatible con OpenAI para usar un modelo de otro proveedor.",
        "confirm_own_key": "Por favor, confirma que esta es tu propia clave de API.",
        "enter_file_name": "Por favor, introduce un nombre de archivo.",
        "enter_api_key": "Por favor, introduce una clave de API.",
        "invalid_file_name": "Nombre de archivo no válido.",
        "overwrite_title": "¿Sobrescribir?",
        "overwrite_msg": "'{filename}' ya existe. ¿Deseas sobrescribirlo?",
        "could_not_save": "No se pudo guardar la clave: {e}",
        "saved_and_activated": "Guardado y activado '{filename}' (modelo: {model}, URL base: {url}).",
        "openai_keys_heading": "Claves del Modelo de Transcripción de Audio",
        "deepseek_keys_heading": "Claves del Modelo de Procesamiento de Prompts",
        "active_marker": "  (activo)",
        "custom_endpoint_marker": "  [endpoint personalizado]",
        "btn_activate_selected": "Activar Modelo Seleccionado",
        "btn_edit_model_url": "Editar Modelo y URL",
        "now_using_openai": "Usando ahora '{fn}' para Transcripción de Audio (modelo: {model}).",
        "now_using_deepseek": "Usando ahora '{fn}' para Procesamiento de Prompts (modelo: {model}).",
        "could_not_load": "No se pudo cargar '{fn}': {e}",
        "edit_model_dialog_title": "Editar Modelo",
        "edit_model_dialog_msg": "Modelo para '{fn}':",
        "edit_base_url_dialog_title": "Editar URL Base",
        "edit_base_url_openai_msg": "URL base para '{fn}' — deja en blanco para el endpoint predeterminado de OpenAI, o apunta a cualquier API compatible con OpenAI para usar el modelo de otro proveedor:",
        "edit_base_url_deepseek_msg": "URL base para '{fn}' — deja en blanco para {url}, o apunta a cualquier API compatible con OpenAI para usar el modelo de otro proveedor:",
        "updated_active_key": "Clave activa '{fn}' actualizada — modelo: {model}, URL base: {url}.",
        "updated_key": "'{fn}' actualizada — modelo: {model}, URL base: {url}.",
        "default_word": "predeterminado",

        "emotions": {
            "angry": "Enojado", "contempt": "Desprecio", "disgust": "Asco", "fear": "Miedo",
            "happy": "Feliz", "neutral": "Neutral", "sad": "Triste", "surprise": "Sorpresa",
        },
    },
}

LANG_FILE = "./extras/language.txt"
LANG = "en"
try:
    if os.path.exists(LANG_FILE):
        with open(LANG_FILE, "r", encoding="utf-8") as f:
            saved = f.read().strip()
        if saved in TRANSLATIONS:
            LANG = saved
except Exception:
    pass


def tr(key: str) -> str:
    return TRANSLATIONS.get(LANG, TRANSLATIONS["en"]).get(key, TRANSLATIONS["en"].get(key, key))


def trf(key: str, **kwargs) -> str:
    return tr(key).format(**kwargs)


def emotionLabel(emo: str) -> str:
    emotions = TRANSLATIONS.get(LANG, TRANSLATIONS["en"]).get("emotions", {})
    return emotions.get(emo, emo.capitalize() if emo else emo)


def setLanguage(lang: str, root=None):
    """Persists the choice and, if given the main root, rebuilds the
    Settings window immediately. Other already-open windows (Chat, Model
    Selector, etc.) pick up the new language the next time they're opened —
    no full app restart needed, just close and reopen that window.

    Every Toplevel window is a CHILD of root in Tkinter's own widget
    hierarchy (not a separate thread — Tkinter is single-threaded; only the
    camera/audio/analysis work uses real daemon threads), so rebuilding
    Settings via root.winfo_children() also tears down any other window
    that happens to be open. That's fine for the windows themselves, but
    Chat/Control Logs register global callback hooks (chat_ui_update etc.)
    that only get cleared by their own WM_DELETE_WINDOW handler — which
    never runs when destroyed this way. Clear them explicitly here first,
    or the automatic pipeline could later try to update a widget that no
    longer exists and crash.
    """
    global LANG, chat_ui_update, chat_status_set, control_ui_update, control_status_set
    if lang not in TRANSLATIONS:
        return
    LANG = lang
    try:
        os.makedirs(KEYS_DIR, exist_ok=True)
        with open(LANG_FILE, "w", encoding="utf-8") as f:
            f.write(lang)
    except Exception as e:
        print(f"[Language] Could not persist language choice: {e}")
    if root is not None:
        chat_ui_update = None
        chat_status_set = None
        control_ui_update = None
        control_status_set = None
        for child in root.winfo_children():
            child.destroy()
        buildSettingsWindow(root)

# ── API key management ──────────────────────────────────────────────────────────
# Keys are stored as individual plain-text files inside KEYS_DIR: the API
# key on the first line, and an optional model name on the second line (so
# each saved key can be paired with whatever model the user wants to use it
# with — e.g. a different Whisper/transcription model, or a different
# DeepSeek model like deepseek-reasoner instead of deepseek-v4-flash). A small
# JSON sidecar (keys_meta.json) records which service each file belongs to,
# so the "Model Selector" window can list them separately and let the user pick
# which one — key AND model together — is active for each service.
KEYS_DIR = "./extras"
os.makedirs(KEYS_DIR, exist_ok=True)
KEYS_META_FILE = os.path.join(KEYS_DIR, "keys_meta.json")

DEFAULT_OPENAI_KEY_FILE   = "wak.txt"
DEFAULT_DEEPSEEK_KEY_FILE = "dsk.txt"

DEFAULT_OPENAI_MODEL   = "whisper-1"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"

# Blank = use the OpenAI SDK's built-in default endpoint (api.openai.com).
# The DeepSeek slot defaults to DeepSeek's endpoint, but — since this just
# uses the standard OpenAI SDK — either slot can be pointed at ANY
# OpenAI-compatible API (OpenAI itself, Groq, Together, Fireworks,
# OpenRouter, Mistral, a local Ollama/LM Studio server, etc.) by setting a
# different base URL, to actually use a model from another company.
DEFAULT_OPENAI_BASE_URL   = ""
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

openai_client   = None
deepseek_client = None
active_openai_key_file   = None
active_deepseek_key_file = None
active_openai_model      = DEFAULT_OPENAI_MODEL
active_deepseek_model    = DEFAULT_DEEPSEEK_MODEL
active_openai_base_url   = DEFAULT_OPENAI_BASE_URL
active_deepseek_base_url = DEFAULT_DEEPSEEK_BASE_URL
key_clients_lock = threading.Lock()


def loadKeyFile(filename: str) -> str:
    """Returns just the API key (first line)."""
    path = os.path.join(KEYS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.readline().strip()


def loadKeyModel(filename: str, default_model: str) -> str:
    """Returns the model name stored on the second line, or default_model if
    that line is missing/blank — keeps older key files (saved before models
    were supported) working without needing to be re-saved."""
    path = os.path.join(KEYS_DIR, filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) >= 2 and lines[1].strip():
            return lines[1].strip()
    except Exception:
        pass
    return default_model


def loadKeyBaseURL(filename: str, default_base_url: str) -> str:
    """Returns the API base URL stored on the third line, or default_base_url
    if that line is missing/blank — keeps older key files (saved before this
    was supported) working without needing to be re-saved."""
    path = os.path.join(KEYS_DIR, filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if len(lines) >= 3 and lines[2].strip():
            return lines[2].strip()
    except Exception:
        pass
    return default_base_url


def saveKeyFileFull(filename: str, key_value: str, model_name: str, base_url: str):
    path = os.path.join(KEYS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(key_value.strip() + "\n")
        f.write((model_name or "").strip() + "\n")
        f.write((base_url or "").strip() + "\n")


def updateKeyDetails(filename: str, model_name: str, base_url: str):
    """Rewrites the model + base URL lines for an existing key file, leaving
    the key itself untouched — used by 'Edit Model & URL' so the key never
    needs to be re-entered just to change what it's paired with."""
    key_value = loadKeyFile(filename)
    saveKeyFileFull(filename, key_value, model_name, base_url)


def loadKeysMeta() -> dict:
    if not os.path.exists(KEYS_META_FILE):
        return {}
    try:
        with open(KEYS_META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def saveKeysMeta(meta: dict):
    with open(KEYS_META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def registerKeyFile(filename: str, service: str):
    """Record which service (openai / deepseek) a key file belongs to."""
    meta = loadKeysMeta()
    meta[filename] = service
    saveKeysMeta(meta)


def listKeyFiles(service: str):
    meta = loadKeysMeta()
    return sorted(
        fn for fn, svc in meta.items()
        if svc == service and os.path.exists(os.path.join(KEYS_DIR, fn))
    )


def setOpenAIKeyFile(filename: str):
    global openai_client, active_openai_key_file, active_openai_model, active_openai_base_url
    key = loadKeyFile(filename)
    model = loadKeyModel(filename, DEFAULT_OPENAI_MODEL)
    base_url = loadKeyBaseURL(filename, DEFAULT_OPENAI_BASE_URL)
    client_kwargs = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    with key_clients_lock:
        openai_client = client
        active_openai_key_file = filename
        active_openai_model = model
        active_openai_base_url = base_url
    print(f"[Keys] Active Audio Transcription Model key file set to '{filename}' "
          f"(model: {model}, base URL: {base_url or 'default'}).")


def setDeepSeekKeyFile(filename: str):
    global deepseek_client, active_deepseek_key_file, active_deepseek_model, active_deepseek_base_url
    key = loadKeyFile(filename)
    model = loadKeyModel(filename, DEFAULT_DEEPSEEK_MODEL)
    base_url = loadKeyBaseURL(filename, DEFAULT_DEEPSEEK_BASE_URL)
    client = OpenAI(api_key=key, base_url=base_url or DEFAULT_DEEPSEEK_BASE_URL)
    with key_clients_lock:
        deepseek_client = client
        active_deepseek_key_file = filename
        active_deepseek_model = model
        active_deepseek_base_url = base_url
    print(f"[Keys] Active Prompt Processing Model key file set to '{filename}' "
          f"(model: {model}, base URL: {base_url or DEFAULT_DEEPSEEK_BASE_URL}).")


# Try to load the original default files if they're present, so existing
# setups keep working without any extra steps. If they're missing, the app
# still starts — keys can be added and selected from the "Model Selector" window.
if os.path.exists(os.path.join(KEYS_DIR, DEFAULT_OPENAI_KEY_FILE)):
    registerKeyFile(DEFAULT_OPENAI_KEY_FILE, "openai")
    try:
        setOpenAIKeyFile(DEFAULT_OPENAI_KEY_FILE)
    except Exception as e:
        print(f"[Keys] Could not load default OpenAI key: {e}")

if os.path.exists(os.path.join(KEYS_DIR, DEFAULT_DEEPSEEK_KEY_FILE)):
    registerKeyFile(DEFAULT_DEEPSEEK_KEY_FILE, "deepseek")
    try:
        setDeepSeekKeyFile(DEFAULT_DEEPSEEK_KEY_FILE)
    except Exception as e:
        print(f"[Keys] Could not load default DeepSeek key: {e}")

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)

def logWrite(filename: str, content: str):
    path = os.path.join(LOG_DIR, filename)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n[{timestamp}]\n{content}\n{'─'*60}\n")
    print(f"[Log] Written to {path}")

# ── Shared state ───────────────────────────────────────────────────────────────
outputPrompt   = "No prompt generated yet."
outputResponse = "No response yet."

# In-memory conversation history — volatile (cleared on app restart), unlike
# the on-disk logs in ./logs. This exists purely so reopening the Chat or
# Control Logs window shows what was already said, instead of starting blank
# every time a new Toplevel is created. Each entry is (who, text).
chat_history         = []
control_log_history  = []

# Live-update hooks: set to a callback while the corresponding window is
# open, cleared to None when it's closed. Lets the shared send function (and
# the automatic transcript pipeline) push new lines into whichever of the
# Chat / Control Logs windows happen to be open right now, regardless of
# which one (if either) actually triggered the send.
chat_ui_update      = None   # callback(text) -> append a line to Chat's log
chat_status_set     = None   # callback(text, busy: bool) -> update Chat's status + input state
control_ui_update   = None   # callback(text) -> append a line to Control Logs' log
control_status_set  = None   # callback(text, busy: bool) -> update Control Logs' status + input state

# Reference to the main Tk root, set in main(). Needed so background threads
# (e.g. the transcript pipeline) can safely marshal UI updates onto the Tk
# mainloop thread via app_root.after(0, ...), the same way the windows
# already do for their own worker threads.
app_root = None

# Emotion tracking
current_emotion  = "neutral"
previous_emotion = "neutral"
emotion_lock     = threading.Lock()

# Latest camera frame, shared between the (fast) display loop and the
# (slower) background analysis worker — analysis reads whatever's here
# rather than the display loop waiting on it.
latest_frame = [None]
frame_lock   = threading.Lock()

# Set when a TRIGGER emotion (sad / happy) is detected while recording
emotion_changed_event = threading.Event()
trigger_emotion_ref   = [""]          # mutable container for the stopping emotion

# Resettable so each new recording gets its own fresh trigger-eligibility
# window — see startRecording() and emotionAnalysisWorker(). If this stayed
# local to the worker thread (as it originally did), one successful trigger
# would block every subsequent one for the full cooldown, regardless of how
# many separate recordings happened in between.
last_emotion_change_time = 0.0

# The in-progress candidate for a sustained change: an emotion currently
# differing from previous_emotion that's been continuously observed since
# pending_sustain_since. Resettable per-recording for the same reason
# last_emotion_change_time is — see startRecording().
pending_sustain_emotion = None
pending_sustain_since   = 0.0

# ── LibreFace configuration ─────────────────────────────────────────────────────
# LibreFace's Python API (get_facial_attributes_image) works on an image file
# path rather than an in-memory frame, so each analyzed webcam frame gets
# written out before inference. Model weights are downloaded automatically
# on first use to ./libreface_weights/.
#
# IMPORTANT: each frame gets a FRESH, UNIQUE filename (not a fixed reused
# path). LibreFace caches intermediate aligned-face output in temp_dir keyed
# by the input filename — reusing one fixed filename means every subsequent
# call can just return the first frame's cached result instead of actually
# re-analyzing the new pixels, which looks like "it never detects a change".
LIBREFACE_FRAME_DIR = "./libreface_frames"
os.makedirs(LIBREFACE_FRAME_DIR, exist_ok=True)

LIBREFACE_TEMP_DIR = "./libreface_temp"
os.makedirs(LIBREFACE_TEMP_DIR, exist_ok=True)

# LibreFace's internal alignment step writes its aligned-face output to
# <temp_dir>/<basename of the input image's parent folder>/<name>_aligned.png
# — it does NOT create that nested subfolder itself, so every analysis call
# fails with "No such file or directory" unless it already exists.
os.makedirs(os.path.join(LIBREFACE_TEMP_DIR, os.path.basename(LIBREFACE_FRAME_DIR)), exist_ok=True)

try:
    import torch
    LIBREFACE_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
except Exception:
    # If torch isn't importable for some reason, fall back safely rather
    # than crashing the whole app over device detection.
    LIBREFACE_DEVICE = "cpu"

print(f"[LibreFace] Using device: {LIBREFACE_DEVICE}")

# LibreFace's facial_expression output uses capitalized, full-word labels;
# map them down to the lowercase labels the rest of the app already uses.
LIBREFACE_EXPRESSION_MAP = {
    "Neutral":   "neutral",
    "Happiness": "happy",
    "Sadness":   "sad",
    "Surprise":  "surprise",
    "Fear":      "fear",
    "Disgust":   "disgust",
    "Anger":     "angry",
    "Contempt":  "contempt",
}

# LibreFace additionally supports "Contempt", which DeepFace didn't.
ALL_EMOTIONS = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

trigger_emotions_lock = threading.Lock()
TRIGGER_EMOTIONS = {"surprise", "angry", "happy"}   # only these stop the recording (user-editable)

def getTriggerEmotions():
    with trigger_emotions_lock:
        return set(TRIGGER_EMOTIONS)

def setTriggerEmotions(new_set):
    global TRIGGER_EMOTIONS
    with trigger_emotions_lock:
        TRIGGER_EMOTIONS = set(new_set)


def debugSetEmotion(emo: str):
    """Manually overrides the detected emotion, independent of whether the
    camera/analysis worker is running. Mimics what the real analysis worker
    does on a genuine SUSTAINED, CONFIDENT detection — including firing the
    same recording-stop trigger — so it's useful for testing that path
    without needing to actually hold the expression at the camera for
    SUSTAIN_SECONDS. Deliberately bypasses the persistence requirement, the
    confidence threshold, AND the post-trigger cooldown — this is an
    instant, unconditional override for testing, not a simulation of a
    slowly-accumulating real detection.

    Note: if the camera IS running, the real analysis worker will overwrite
    this on its next cycle, since nothing here pauses it — this is a one-off
    nudge, not a persistent lock on the detected emotion.
    """
    global current_emotion, previous_emotion
    with emotion_lock:
        current_emotion = emo
        previous_emotion = emo
    print(f"[Debug] Emotion manually set to '{emo}'.")

    if emo in getTriggerEmotions():
        with recording_lock:
            currently_recording = is_recording
        if currently_recording:
            trigger_emotion_ref[0] = emo
            emotion_changed_event.set()

# Audio recording
is_recording   = False
recording_lock = threading.Lock()
audio_thread   = None

# Camera
camera_thread   = None
camera_running  = False
camera_lock     = threading.Lock()

# Global app-shutdown signal. Every background loop checks this so the whole
# program can exit cleanly instead of leaving threads / camera / audio streams
# dangling when the window closes.
app_stop_event = threading.Event()

# ── Audio recording ────────────────────────────────────────────────────────────
AUDIO_FORMAT   = pa.paInt16
AUDIO_CHANNELS = 1
AUDIO_RATE     = 44100
AUDIO_CHUNK    = 1024
OUTPUT_FILE    = "recording.mp3"
MP3_BITRATE    = 128

def recordAudio():
    global is_recording, outputPrompt, outputResponse

    audio  = pa.PyAudio()
    stream = audio.open(
        format=AUDIO_FORMAT,
        channels=AUDIO_CHANNELS,
        rate=AUDIO_RATE,
        input=True,
        frames_per_buffer=AUDIO_CHUNK,
    )

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(MP3_BITRATE)
    encoder.set_in_sample_rate(AUDIO_RATE)
    encoder.set_channels(AUDIO_CHANNELS)
    encoder.set_quality(2)

    mp3_chunks = []
    print("[Audio] Recording started (MP3).")

    while True:
        with recording_lock:
            still_recording = is_recording
        if not still_recording or emotion_changed_event.is_set() or app_stop_event.is_set():
            break
        pcm_data  = stream.read(AUDIO_CHUNK, exception_on_overflow=False)
        mp3_chunk = encoder.encode(pcm_data)
        if mp3_chunk:
            mp3_chunks.append(mp3_chunk)

    mp3_chunks.append(encoder.flush())
    stream.stop_stream()
    stream.close()
    audio.terminate()

    with open(OUTPUT_FILE, "wb") as f:
        for chunk in mp3_chunks:
            f.write(chunk)
    print(f"[Audio] Saved to '{OUTPUT_FILE}'.")

    # Capture which emotion stopped the recording
    stopping_emotion = trigger_emotion_ref[0] or "unknown"

    with recording_lock:
        is_recording = False
    emotion_changed_event.clear()

    # Don't kick off the API pipeline if we're shutting down anyway
    if not app_stop_event.is_set():
        threading.Thread(target=pipeline, args=(OUTPUT_FILE, stopping_emotion), daemon=True).start()


def _appendChatUI(text):
    if chat_ui_update and app_root:
        app_root.after(0, lambda: chat_ui_update(text))

def _setChatStatus(text, busy):
    if chat_status_set and app_root:
        app_root.after(0, lambda: chat_status_set(text, busy))

# Chat's input needs to stay locked until EVERY response tied to one
# exchange is back — a manually typed message only needs its own tagged
# reply (1), but an automatically triggered recording needs both that
# tagged reply AND the separate meta-analysis reply pipeline() sends
# afterward (2 total) before it's safe to let the user type again. A plain
# busy flag can't represent "still waiting on a second thing" once the
# first response already came back, so this uses a small pending counter
# instead — input re-enables only once it reaches zero.
chat_pending_lock  = threading.Lock()
chat_pending_count = 0

def _chatLockAdd(n=1):
    global chat_pending_count
    with chat_pending_lock:
        chat_pending_count += n
    _setChatStatus(tr("waiting_for_response"), True)

def _chatLockRelease():
    global chat_pending_count
    with chat_pending_lock:
        chat_pending_count = max(0, chat_pending_count - 1)
        remaining = chat_pending_count
    if remaining <= 0:
        _setChatStatus("", False)

def _appendControlUI(text):
    if control_ui_update and app_root:
        app_root.after(0, lambda: control_ui_update(text))

def _setControlStatus(text, busy):
    if control_status_set and app_root:
        app_root.after(0, lambda: control_status_set(text, busy))


def sendToBothLogs(message_text: str, emotion: str):
    """Sends the same message text to DeepSeek twice, in parallel — once
    tagged with the given emotion (the Chat / experimental condition), once
    exactly as typed (the Control Logs / control condition) — and records +
    displays each response in its own history and, if open, its own window.
    Used both by the Chat/Control windows' own entry boxes and by the
    automatic transcript pipeline, so a typed message or a recorded
    transcript both fan out the same way."""
    message_text = (message_text or "").strip()
    if not message_text:
        return

    tagged_prompt = f"[Detected emotion: {emotionLabel(emotion)}] {message_text}"

    you_chat_line = f"{tr('you_label')} ({emotionLabel(emotion)}): {message_text}"
    chat_history.append(you_chat_line)
    _appendChatUI(you_chat_line)
    _chatLockAdd(1)

    you_control_line = f"{tr('you_label')}: {message_text}"
    control_log_history.append(you_control_line)
    _appendControlUI(you_control_line)
    _setControlStatus(tr("waiting_for_response"), True)

    def chat_worker():
        try:
            if deepseek_client is None:
                raise RuntimeError(tr("no_ai_key_error"))
            ds_response = deepseek_client.chat.completions.create(
                model=active_deepseek_model,
                messages=[{"role": "user", "content": tagged_prompt}],
            )
            reply = ds_response.choices[0].message.content.strip()
        except Exception as e:
            reply = f"[AI error: {e}]"

        try:
            logWrite("chat.txt", f"Prompt: {tagged_prompt}\nResponse: {reply}")
            bot_line = f"{tr('ai_label')}: {reply}"
            chat_history.append(bot_line)
            _appendChatUI(bot_line)
        finally:
            # Guaranteed even if logging/UI-update above throws unexpectedly
            # — otherwise Chat's input could stay locked forever.
            _chatLockRelease()

    def control_worker():
        try:
            if deepseek_client is None:
                raise RuntimeError(tr("no_ai_key_error"))
            ds_response = deepseek_client.chat.completions.create(
                model=active_deepseek_model,
                messages=[{"role": "user", "content": message_text}],
            )
            reply = ds_response.choices[0].message.content.strip()
        except Exception as e:
            reply = f"[AI error: {e}]"

        logWrite("control_logs.txt", f"Prompt: {message_text}\nResponse: {reply}")
        bot_line = f"{tr('ai_label')}: {reply}"
        control_log_history.append(bot_line)
        _appendControlUI(bot_line)
        _setControlStatus("", False)

    # Both calls fire at the same time, in their own threads, rather than
    # one waiting on the other — "send two messages at once."
    threading.Thread(target=chat_worker, daemon=True).start()
    threading.Thread(target=control_worker, daemon=True).start()


def pipeline(audio_path: str, gesture: str):
    global outputPrompt, outputResponse

    # Locks Chat's input for this pipeline's own meta-analysis response, on
    # top of whatever sendToBothLogs below separately locks for the tagged
    # transcript response — added right at the start so input locks the
    # instant an automatic trigger fires, not partway through.
    _chatLockAdd(1)
    released = False
    try:
        # 1. Transcribe with Whisper
        print("[Whisper] Transcribing…")
        try:
            if openai_client is None:
                raise RuntimeError(tr("no_transcription_key_error"))
            with open(audio_path, "rb") as af:
                transcript_obj = openai_client.audio.transcriptions.create(
                    model=active_openai_model,
                    file=af,
                )
            transcript = transcript_obj.text.strip()
        except Exception as e:
            transcript = f"[Transcription error: {e}]"
        print(f"[Whisper] Transcript: {transcript}")

        # The raw transcript also gets sent through the same dual Chat/Control
        # pipeline as a typed message would — tagged with the triggering
        # emotion for Chat, untagged for Control Logs — so both logs show what
        # was actually said, not just the meta-analysis prompt below.
        sendToBothLogs(transcript, gesture)

        # 2. Build prompt
        prompt_text = (
            f"In this experiment, the subject appeared {gesture} at the end of "
            f"this snippet of this conversation: {transcript}. "
            f"The observed facial-expression label is an uncertain "
            f"visual cue and may not reflect the person's internal "
            f"emotional state. Based on the transcript, provide at "
            f"most three tentative interpretations, one neutral "
            f"clarifying question, and one optional conversational "
            f"response. Explicitly acknowledge uncertainty."
        )
        outputPrompt = prompt_text
        logWrite("prompts.txt", prompt_text)

        # 3. Send to DeepSeek
        print("[DeepSeek] Sending prompt…")
        try:
            if deepseek_client is None:
                raise RuntimeError(tr("no_ai_key_error"))
            ds_response = deepseek_client.chat.completions.create(
                model=active_deepseek_model,
                messages=[{"role": "user", "content": prompt_text}],
            )
            response_text = ds_response.choices[0].message.content.strip()
        except Exception as e:
            response_text = f"[DeepSeek error: {e}]"
        print(f"[DeepSeek] Response: {response_text}")

        outputResponse = response_text
        logWrite("responses.txt", response_text)

        # Also show this meta-analysis exchange in the Chat window itself, right
        # after the transcript exchange sendToBothLogs already added above — not
        # just written silently to prompts.txt/responses.txt.
        meta_line = f"{tr('you_label')}: {prompt_text}"
        chat_history.append(meta_line)
        _appendChatUI(meta_line)
        meta_reply_line = f"{tr('ai_label')}: {response_text}"
        chat_history.append(meta_reply_line)
        _appendChatUI(meta_reply_line)
        _chatLockRelease()
        released = True
    finally:
        # Safety net: if anything above raised unexpectedly (outside the
        # two already-guarded API calls), this guarantees the lock still
        # gets released instead of leaving Chat's input stuck forever.
        if not released:
            _chatLockRelease()


def startRecording():
    global is_recording, audio_thread, last_emotion_change_time
    global pending_sustain_emotion, pending_sustain_since
    with recording_lock:
        if is_recording:
            print("[Audio] Already recording.")
            return
        is_recording = True

    trigger_emotion_ref[0] = ""
    emotion_changed_event.clear()
    # Fresh window for THIS recording — otherwise a trigger from an earlier,
    # unrelated recording keeps blocking this one until the full cooldown
    # elapses since that old trigger, not since this recording began.
    last_emotion_change_time = 0.0
    # Same reasoning for any in-progress sustain candidate — a streak that
    # started accumulating before this recording began (tied to whatever
    # was happening in an earlier, unrelated context) shouldn't count
    # toward this recording's trigger.
    pending_sustain_emotion = None
    pending_sustain_since = 0.0
    audio_thread = threading.Thread(target=recordAudio, daemon=True)
    audio_thread.start()


def stopRecording():
    global is_recording
    with recording_lock:
        is_recording = False


# ── Video feed ─────────────────────────────────────────────────────────────────
EMOTION_CHANGE_COOLDOWN = 2.0  # POST-registration refractory period: minimum time after a sustained change IS registered before the NEXT one can register. Does NOT control how long an emotion must persist BEFORE registering — that's SUSTAIN_SECONDS below. These are two separate, orthogonal concepts.
MIN_ANALYSIS_GAP = 0.1  # floor between analysis starts, in case inference ever runs faster than this
ANALYSIS_MAX_DIM = 320  # frame is downscaled to this before analysis — LibreFace resizes internally to its own fixed input size regardless, so this cuts disk I/O and preprocessing time with negligible accuracy cost

# ── Sustained-change detection ──────────────────────────────────────────────
# A detected emotion only registers as a genuine "sustained change" once the
# SAME classification has held continuously for at least SUSTAIN_SECONDS —
# a single differing frame is no longer enough on its own. This is
# time-based rather than a raw frame count, since analysis cadence varies
# with inference speed (MIN_ANALYSIS_GAP is only a floor, not a fixed
# rate) — in practice, requiring N continuous seconds still inherently
# requires multiple consecutive matching frames whenever analysis runs
# faster than that, it's just not pinned to an exact frame count.
SUSTAIN_SECONDS = 1.0

# Frames below this confidence are treated as inconclusive: skipped
# entirely (neither extending nor resetting an in-progress sustain streak),
# rather than either accepted outright or treated as a contradicting
# sample.
#
# ⚠ NOT YET CALIBRATED — this default is a placeholder, not a validated
# value. It's set low deliberately: the one real sample seen so far had AU
# intensities in the ~0.01-0.15 range, nowhere near the 0-1 scale a softmax
# confidence would use, so leaving this at a value tuned for THAT kind of
# signal would silently reject nearly every frame. Before relying on this
# in a real experiment: log get_au_proxy_confidence()'s raw output across a
# real session (both clearly-neutral and clearly-expressive moments), look
# at the actual distribution, and pick a threshold that separates them —
# this is precisely the "experimentally calibrated, not fixed" answer your
# methodology should give.
CONFIDENCE_THRESHOLD = 0.03

# CONFIRMED via test_confidence_key.py (full result-dict dump inspected):
# LibreFace's get_facial_attributes_image() does NOT expose a confidence or
# probability value for "facial_expression" under any name. This list is
# kept only as a forward-compatible check in case a future LibreFace
# version adds one; right now none of these will ever match, so
# get_confidence() falls through to the AU-based proxy below.
CONFIDENCE_KEY_CANDIDATES = [
    "facial_expression_confidence", "facial_expression_probability",
    "facial_expression_prob", "facial_expression_score", "expression_confidence",
]

# ── AU-intensity-based proxy confidence ─────────────────────────────────────
# Since no native confidence exists, this asks a DIFFERENT question as a
# stand-in: for the predicted expression, how strongly are the specific
# facial muscles (Action Units) that FACS literature associates with THAT
# expression actually activated? This is NOT the classifier's own
# uncertainty — it's an independent, post-hoc plausibility check built from
# a different signal that happens to be available. Report it as exactly
# that in the methodology, not as "the model's confidence."
#
# AU prototypes below are drawn from Chhikara et al., "Visual and Textual
# Prompts in VLLMs for Enhancing Emotion Recognition" (arXiv:2504.17224,
# Table III), itself grounded in standard FACS/EMFACS literature. Several
# AUs in the literature prototypes aren't present in LibreFace's
# au_intensities output at all (confirmed empirically — only in the
# separate binary detected_aus, or not modeled by LibreFace at all) — those
# are excluded here and noted per emotion. ANGER and CONTEMPT end up with
# meaningfully weaker/noisier proxies as a direct result: anger only has 2
# of its 4 literature-defining AUs available, and contempt's second AU (14)
# has no intensity value at all, leaving only AU12 — which is ALSO
# happiness's primary AU, making contempt inherently ambiguous with this
# AU set. This is a genuine limitation of the proxy, worth stating plainly
# rather than glossed over.
EMOTION_AU_PROTOTYPES = {
    "happy":     [6, 12, 25],
    "sad":       [1, 4, 15],
    "surprise":  [1, 2, 4, 5, 25, 26],
    "fear":      [1, 2, 4, 5, 20, 25, 26],       # AU7, AU11 excluded — not in au_intensities
    "disgust":   [6, 9, 15, 17],                  # AU11 excluded — not in au_intensities
    "angry":     [4, 5],                          # AU7, AU23 excluded — only 2 of 4 prototype AUs available
    "contempt":  [12],                            # AU14 excluded (binary-only); ambiguous with "happy"
    # "neutral" deliberately has no entry — see get_au_proxy_confidence()
}

_confidence_key_logged = False  # only print the confidence-source resolution once, not every frame


def _au_intensity(result: dict, au: int):
    val = result.get(f"au_{au}_intensity")
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _prototype_score(result: dict, emotion: str):
    """Mean AU intensity across the AUs prototypically associated with
    `emotion` (see EMOTION_AU_PROTOTYPES), or None if none of those AUs
    have intensity data in this particular result."""
    aus = EMOTION_AU_PROTOTYPES.get(emotion)
    if not aus:
        return None
    values = [v for v in (_au_intensity(result, au) for au in aus) if v is not None]
    return (sum(values) / len(values)) if values else None


def get_au_proxy_confidence(result: dict, emotion: str):
    """Proxy confidence for the given PREDICTED emotion. Neutral has no AUs
    of its own in FACS terms, so it's modeled as the inverse of the
    strongest evidence for any OTHER emotion instead — i.e. neutral is
    'confident' precisely when nothing else has strong support. Returns
    None only if there's no usable AU data at all (e.g. analysis failed)."""
    if emotion == "neutral":
        other_scores = [s for e in EMOTION_AU_PROTOTYPES
                         for s in [_prototype_score(result, e)] if s is not None]
        return max(0.0, 1.0 - max(other_scores)) if other_scores else None
    return _prototype_score(result, emotion)


def get_confidence(result: dict, emotion: str):
    """Returns a confidence for the given PREDICTED emotion: a native
    confidence field if one ever exists (currently confirmed absent — see
    CONFIDENCE_KEY_CANDIDATES), else the AU-intensity-based proxy (see
    EMOTION_AU_PROTOTYPES and get_au_proxy_confidence()). Returns None only
    if NEITHER signal is available, in which case the caller treats the
    frame as confident by default rather than discarding it."""
    global _confidence_key_logged
    for key in CONFIDENCE_KEY_CANDIDATES:
        if key in result:
            try:
                value = float(result[key])
                if not _confidence_key_logged:
                    print(f"[Confidence] Using result['{key}'] as the confidence score.")
                    _confidence_key_logged = True
                return value
            except (TypeError, ValueError):
                continue

    proxy = get_au_proxy_confidence(result, emotion)
    if proxy is not None:
        if not _confidence_key_logged:
            print(f"[Confidence] No native confidence field — using the AU-intensity "
                  f"proxy instead (see EMOTION_AU_PROTOTYPES). CONFIDENCE_THRESHOLD "
                  f"({CONFIDENCE_THRESHOLD}) is an UNCALIBRATED placeholder — see the "
                  f"comment above it before trusting this in a real experiment.")
            _confidence_key_logged = True
        return proxy

    if not _confidence_key_logged:
        print("[Confidence] No confidence signal available at all (native or AU-proxy). "
              "Every frame will be treated as confident.")
        _confidence_key_logged = True
    return None

def emotionAnalysisWorker():
    """Runs in its own thread, separate from the display loop. Repeatedly
    grabs whatever the most recent camera frame is and analyzes it — since
    this doesn't block frame capture/display, the preview stays smooth
    regardless of how long LibreFace's inference actually takes."""
    global current_emotion, previous_emotion, last_emotion_change_time
    global pending_sustain_emotion, pending_sustain_since

    last_analysis_time = 0.0

    while True:
        with camera_lock:
            still_running = camera_running
        if not still_running or app_stop_event.is_set():
            break

        now = time.time()
        if now - last_analysis_time < MIN_ANALYSIS_GAP:
            time.sleep(MIN_ANALYSIS_GAP)
            continue

        with frame_lock:
            frame = latest_frame[0]
        if frame is None:
            time.sleep(0.05)
            continue

        last_analysis_time = now
        frame_path = os.path.join(LIBREFACE_FRAME_DIR, f"{uuid.uuid4().hex}.jpg")
        try:
            # Downscale before writing to disk — LibreFace resizes internally
            # to its own fixed input size regardless, so this cuts disk I/O
            # and preprocessing time at negligible accuracy cost. Skipped
            # entirely if the frame's already smaller than ANALYSIS_MAX_DIM.
            h, w = frame.shape[:2]
            scale = min(1.0, ANALYSIS_MAX_DIM / max(h, w))
            frame_to_analyze = (
                cv.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)
                if scale < 1.0 else frame
            )

            # LibreFace works on an image file, not an in-memory frame,
            # so the current frame gets written out before inference.
            # A fresh filename every time avoids LibreFace's filename-keyed
            # caching returning a stale result from an earlier frame.
            cv.imwrite(frame_path, frame_to_analyze)
            result = libreface.get_facial_attributes_image(
                image_path=frame_path,
                temp_dir=LIBREFACE_TEMP_DIR,
                device=LIBREFACE_DEVICE,
            )
            label = result.get("facial_expression", "Neutral")
            detected_emotion = LIBREFACE_EXPRESSION_MAP.get(label, "neutral")
            confidence = get_confidence(result, detected_emotion)
        except Exception as e:
            detected_emotion = "neutral"
            confidence = None
            print(f"[LibreFace] Analysis failed, falling back to neutral: {e}")
            traceback.print_exc()
        finally:
            try:
                os.remove(frame_path)
            except OSError:
                pass

        with emotion_lock:
            current_emotion = detected_emotion  # live readout updates every cycle regardless of confidence/persistence
            prev            = previous_emotion

        confident_enough = True if confidence is None else confidence >= CONFIDENCE_THRESHOLD
        if not confident_enough:
            # Inconclusive frame — skip entirely: doesn't extend OR reset
            # any in-progress sustain streak. A single noisy low-confidence
            # sample shouldn't be able to invalidate an otherwise-genuine
            # sustained change.
            continue

        if detected_emotion == prev:
            # Matches the currently-registered state — no candidate change in progress.
            pending_sustain_emotion = None
            pending_sustain_since = 0.0
        elif detected_emotion == pending_sustain_emotion:
            # Continuing an existing candidate streak.
            if now - pending_sustain_since >= SUSTAIN_SECONDS:
                # Held long enough to count as genuinely sustained. Whether
                # it's actually ACTED on yet still depends on the separate
                # post-trigger refractory cooldown below — being sustained
                # doesn't override that, it just makes this emotion eligible.
                if now - last_emotion_change_time >= EMOTION_CHANGE_COOLDOWN:
                    print(f"[Emotion] Sustained change detected: {prev} → {detected_emotion} "
                          f"(held {now - pending_sustain_since:.1f}s, confidence={confidence})")
                    last_emotion_change_time = now
                    with emotion_lock:
                        previous_emotion = detected_emotion
                    pending_sustain_emotion = None
                    pending_sustain_since = 0.0

                    # Only stop recording for trigger emotions
                    if detected_emotion in getTriggerEmotions():
                        with recording_lock:
                            currently_recording = is_recording
                        if currently_recording:
                            trigger_emotion_ref[0] = detected_emotion
                            emotion_changed_event.set()
                # else: sustained long enough, just still inside the
                # post-trigger refractory window — keep the streak alive
                # rather than resetting it, so it registers the instant the
                # refractory period ends instead of re-accumulating from zero.
            # else: not yet held long enough — keep waiting.
        else:
            # A genuinely different candidate emotion appeared — start a fresh streak.
            pending_sustain_emotion = detected_emotion
            pending_sustain_since = now


def videoFeed():
    """Runs entirely in its own thread. Owns the OpenCV window and the
    camera device for the duration it's active, and releases both cleanly
    when stopped — either by the user, by pressing 'q' in the feed window,
    or by the app shutting down. Only handles capture/display — emotion
    analysis runs in a separate worker thread so a slow inference call never
    freezes the preview."""
    global camera_running

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("[Camera] Error: Could not open camera.")
        with camera_lock:
            camera_running = False
        return

    print("[Camera] Feed started. Press 'q' or the Stop Camera button to quit.")

    analysis_thread = threading.Thread(target=emotionAnalysisWorker, daemon=True)
    analysis_thread.start()

    while True:
        with camera_lock:
            still_running = camera_running
        if not still_running or app_stop_event.is_set():
            break

        ret, frame = cap.read()
        if not ret:
            print("[Camera] Error: Failed to capture frame.")
            break

        with frame_lock:
            latest_frame[0] = frame.copy()

        with emotion_lock:
            display_emo = current_emotion
        cv.putText(frame, f"Emotion: {display_emo}", (10, 35),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv.LINE_AA)

        cv.imshow("Camera Feed", frame)
        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    with camera_lock:
        camera_running = False
    cap.release()
    cv.destroyAllWindows()
    with frame_lock:
        latest_frame[0] = None
    analysis_thread.join(timeout=3.0)
    print("[Camera] Feed stopped, camera released.")


def startCamera():
    global camera_thread, camera_running
    with camera_lock:
        if camera_running:
            print("[Camera] Already running.")
            return
        camera_running = True
    camera_thread = threading.Thread(target=videoFeed, daemon=True)
    camera_thread.start()


def stopCamera():
    global camera_running
    with camera_lock:
        camera_running = False


# ── Reading guide window (Toplevel) ─────────────────────────────────────────────
def openReadingGuideWindow(root):
    win = tk.Toplevel(root)
    win.title(tr("reading_guide_title"))
    win.geometry("700x480")

    tk.Label(win, text=tr("reading_guide_header"), font=("Arial", 12, "bold")).pack(pady=10)

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=6)

    frame = tk.Frame(win)
    frame.pack(fill="both", expand=True, padx=20, pady=(0, 14))

    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side="right", fill="y")

    text_box = tk.Text(frame, wrap="word", font=("Arial", 11),
                       yscrollcommand=scrollbar.set, state="disabled",
                       relief="flat", bg=win.cget("bg"))
    text_box.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=text_box.yview)

    def loadGuide(n):
        path = f"./extras/{n}.txt"
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            content = trf("file_not_found", path=path)
        except Exception as e:
            content = trf("error_reading_file", e=e)
        text_box.config(state="normal")
        text_box.delete("1.0", "end")
        text_box.insert("end", content)
        text_box.config(state="disabled")

    for i in range(1, 4):
        tk.Button(btn_frame, text=trf("guide_btn", n=i), width=12,
                  command=lambda n=i: loadGuide(n)).pack(side="left", padx=8)


# ── Emotion filter window (Toplevel) ────────────────────────────────────────────
def openEmotionFilterWindow(root, on_change=None):
    win = tk.Toplevel(root)
    win.title(tr("filter_title"))
    win.geometry("320x360")
    win.resizable(False, False)

    tk.Label(win, text=tr("filter_header"), font=("Arial", 12, "bold")).pack(pady=(14, 4))
    tk.Label(win, text=tr("filter_subtext"),
             font=("Arial", 9), fg="#555", justify="center").pack(pady=(0, 10))

    active = getTriggerEmotions()
    check_vars = {}

    check_frame = tk.Frame(win)
    check_frame.pack(pady=4)

    def applySelection():
        selected = {emo for emo, var in check_vars.items() if var.get()}
        setTriggerEmotions(selected)
        if on_change:
            on_change(selected)

    for emo in ALL_EMOTIONS:
        var = tk.BooleanVar(value=(emo in active))
        check_vars[emo] = var
        tk.Checkbutton(check_frame, text=emotionLabel(emo), variable=var,
                        font=("Arial", 11), anchor="w", width=18,
                        command=applySelection).pack(anchor="w", padx=20, pady=2)

    def selectAll():
        for var in check_vars.values():
            var.set(True)
        applySelection()

    def selectNone():
        for var in check_vars.values():
            var.set(False)
        applySelection()

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=14)
    tk.Button(btn_frame, text=tr("btn_all"), width=10, command=selectAll).pack(side="left", padx=6)
    tk.Button(btn_frame, text=tr("btn_none"), width=10, command=selectNone).pack(side="left", padx=6)


# ── Debug window (Toplevel) ──────────────────────────────────────────────────────
def openDebugWindow(root):
    win = tk.Toplevel(root)
    win.title(tr("debug_title"))
    win.geometry("300x440")
    win.resizable(False, False)

    tk.Label(win, text=tr("debug_header"), font=("Arial", 12, "bold")).pack(pady=(14, 4))
    tk.Label(
        win,
        text=tr("debug_desc"),
        font=("Arial", 9), fg="#555", justify="center"
    ).pack(pady=(0, 10))

    btn_frame = tk.Frame(win)
    btn_frame.pack(pady=4)

    status_var = tk.StringVar(value="")
    tk.Label(win, textvariable=status_var, font=("Arial", 9), fg="gray").pack(pady=(6, 0))

    def pick(emo):
        debugSetEmotion(emo)
        status_var.set(trf("debug_set_to", emo=emo))

    for emo in ALL_EMOTIONS:
        tk.Button(btn_frame, text=emotionLabel(emo), width=18,
                  command=lambda e=emo: pick(e)).pack(pady=3)


# ── Chat window (Toplevel) ──────────────────────────────────────────────────────
def openChatWindow(root):
    global chat_ui_update, chat_status_set

    win = tk.Toplevel(root)
    win.title(tr("chat_title"))
    win.geometry("650x520")
    win.minsize(500, 380)

    tk.Label(win, text=tr("chat_header"), font=("Arial", 12, "bold")).pack(pady=10)
    tk.Label(win, text=tr("chat_desc"),
             font=("Arial", 9), fg="#555", wraplength=600, justify="left").pack(pady=(0, 6))

    # Pack the entry row and status label to the BOTTOM first, so they
    # always reserve their space and can never get pushed off-screen by
    # the conversation log above them, regardless of window size.
    entry_frame = tk.Frame(win)
    entry_frame.pack(side="bottom", fill="x", padx=20, pady=(4, 16))

    status_var = tk.StringVar(value="")
    tk.Label(win, textvariable=status_var, font=("Arial", 9), fg="gray").pack(side="bottom")

    convo_frame = tk.Frame(win)
    convo_frame.pack(side="top", fill="both", expand=True, padx=20, pady=(0, 10))

    scrollbar = tk.Scrollbar(convo_frame)
    scrollbar.pack(side="right", fill="y")

    convo_box = tk.Text(convo_frame, wrap="word", font=("Arial", 11), height=15,
                        yscrollcommand=scrollbar.set, state="disabled",
                        relief="flat", bg=win.cget("bg"))
    convo_box.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=convo_box.yview)

    def appendConvo(text):
        convo_box.config(state="normal")
        convo_box.insert("end", text + "\n\n")
        convo_box.see("end")
        convo_box.config(state="disabled")

    # Repopulate from whatever's already been said this session, so
    # reopening the window doesn't start blank.
    for line in chat_history:
        appendConvo(line)

    entry_var = tk.StringVar()
    entry = tk.Entry(entry_frame, textvariable=entry_var, font=("Arial", 11))
    entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

    def setStatus(text, busy):
        status_var.set(text)
        state = "disabled" if busy else "normal"
        send_btn.config(state=state)
        entry.config(state=state)
        # Note: deliberately NOT calling entry.focus_set() here — this can be
        # triggered by the other window's send or by the automatic transcript
        # pipeline, so it shouldn't steal keyboard focus from wherever the
        # user actually is.

    def sendMessage():
        user_text = entry_var.get().strip()
        if not user_text:
            return
        entry_var.set("")

        with emotion_lock:
            emo = current_emotion

        # Fans out to both Chat (tagged) and Control Logs (untagged) at once.
        sendToBothLogs(user_text, emo)

    send_btn = tk.Button(entry_frame, text=tr("btn_send"), command=sendMessage)
    send_btn.pack(side="left")
    entry.bind("<Return>", lambda e: sendMessage())

    # Register this window's live-update hooks so sendToBothLogs (called
    # from here, from Control Logs, or from the automatic transcript
    # pipeline) can push new lines/status in even if this window wasn't
    # what triggered the send.
    chat_ui_update = appendConvo
    chat_status_set = setStatus

    def on_close():
        global chat_ui_update, chat_status_set
        chat_ui_update = None
        chat_status_set = None
        win.destroy()

    win.protocol("WM_DELETE_WINDOW", on_close)

    # Ensure the entry actually receives keyboard focus once the window is
    # mapped — calling focus_set() immediately after creation can be lost if
    # the window manager hasn't given the Toplevel focus yet.
    win.lift()
    win.after(100, lambda: (win.focus_force(), entry.focus_set()))


# ── Model Selector window (Toplevel) ───────────────────────────────────────────
def openApiKeysWindow(root):
    win = tk.Toplevel(root)
    win.title(tr("model_selector_title"))
    win.geometry("560x760")
    win.minsize(500, 560)

    tk.Label(win, text=tr("model_selector_header"), font=("Arial", 14, "bold")).pack(pady=(14, 4))
    tk.Label(
        win,
        text=tr("model_selector_desc"),
        font=("Arial", 9), fg="#555", justify="center"
    ).pack(pady=(0, 12))

    # ── Add a new key ──
    add_frame = tk.LabelFrame(win, text=tr("add_new_key"), font=("Arial", 10, "bold"), padx=12, pady=10)
    add_frame.pack(fill="x", padx=16, pady=(0, 14))

    tk.Label(add_frame, text=tr("service_label")).grid(row=0, column=0, sticky="w", pady=4)
    service_var = tk.StringVar(value="openai")
    service_row = tk.Frame(add_frame)
    service_row.grid(row=0, column=1, sticky="w")
    tk.Radiobutton(service_row, text=tr("svc_openai"), variable=service_var, value="openai").pack(side="left")
    tk.Radiobutton(service_row, text=tr("svc_deepseek"), variable=service_var, value="deepseek").pack(side="left")

    tk.Label(add_frame, text=tr("file_name_label")).grid(row=1, column=0, sticky="w", pady=4)
    filename_var = tk.StringVar()
    tk.Entry(add_frame, textvariable=filename_var, width=30).grid(row=1, column=1, sticky="w")

    tk.Label(add_frame, text=tr("api_key_label")).grid(row=2, column=0, sticky="w", pady=4)
    key_var = tk.StringVar()
    key_entry = tk.Entry(add_frame, textvariable=key_var, width=30, show="•")
    key_entry.grid(row=2, column=1, sticky="w")

    show_var = tk.BooleanVar(value=False)
    def toggleShow():
        key_entry.config(show="" if show_var.get() else "•")
    tk.Checkbutton(add_frame, text=tr("show_key"), variable=show_var, command=toggleShow).grid(
        row=3, column=1, sticky="w")

    tk.Label(add_frame, text=tr("model_label")).grid(row=4, column=0, sticky="w", pady=4)
    model_var = tk.StringVar()
    tk.Entry(add_frame, textvariable=model_var, width=30).grid(row=4, column=1, sticky="w")

    model_hint_var = tk.StringVar()
    tk.Label(add_frame, textvariable=model_hint_var, font=("Arial", 8), fg="#777").grid(
        row=5, column=1, sticky="w")

    tk.Label(add_frame, text=tr("base_url_label")).grid(row=6, column=0, sticky="w", pady=4)
    base_url_var = tk.StringVar()
    tk.Entry(add_frame, textvariable=base_url_var, width=30).grid(row=6, column=1, sticky="w")

    base_url_hint_var = tk.StringVar()
    tk.Label(add_frame, textvariable=base_url_hint_var, font=("Arial", 8), fg="#777",
              wraplength=280, justify="left").grid(row=7, column=1, sticky="w")

    def updateHints(*_):
        if service_var.get() == "openai":
            model_hint_var.set(trf("leave_blank_default", model=DEFAULT_OPENAI_MODEL))
            base_url_hint_var.set(tr("openai_base_hint"))
        else:
            model_hint_var.set(trf("leave_blank_default", model=DEFAULT_DEEPSEEK_MODEL))
            base_url_hint_var.set(trf("deepseek_base_hint", url=DEFAULT_DEEPSEEK_BASE_URL))
    service_var.trace_add("write", updateHints)
    updateHints()

    confirm_var = tk.BooleanVar(value=False)
    tk.Checkbutton(add_frame, text=tr("own_api_key"), variable=confirm_var).grid(
        row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))

    add_status_var = tk.StringVar(value="")
    tk.Label(add_frame, textvariable=add_status_var, font=("Arial", 9), fg="#a00",
              wraplength=460, justify="left").grid(
        row=10, column=0, columnspan=2, sticky="w", pady=(4, 0))

    # ── Active key lists, defined below but referenced by saveKey() ──
    def refreshLists():
        openai_listbox.delete(0, "end")
        for fn in listKeyFiles("openai"):
            model = loadKeyModel(fn, DEFAULT_OPENAI_MODEL)
            base = loadKeyBaseURL(fn, DEFAULT_OPENAI_BASE_URL)
            marker = tr("active_marker") if fn == active_openai_key_file else ""
            custom = tr("custom_endpoint_marker") if base != DEFAULT_OPENAI_BASE_URL else ""
            openai_listbox.insert("end", f"{fn}{marker}  —  {model}{custom}")

        deepseek_listbox.delete(0, "end")
        for fn in listKeyFiles("deepseek"):
            model = loadKeyModel(fn, DEFAULT_DEEPSEEK_MODEL)
            base = loadKeyBaseURL(fn, DEFAULT_DEEPSEEK_BASE_URL)
            marker = tr("active_marker") if fn == active_deepseek_key_file else ""
            custom = tr("custom_endpoint_marker") if base != DEFAULT_DEEPSEEK_BASE_URL else ""
            deepseek_listbox.insert("end", f"{fn}{marker}  —  {model}{custom}")

    def saveKey():
        service   = service_var.get()
        raw_name  = filename_var.get().strip()
        key_val   = key_var.get().strip()
        model_val = model_var.get().strip()
        base_url_val = base_url_var.get().strip()

        if not confirm_var.get():
            add_status_var.set(tr("confirm_own_key"))
            return
        if not raw_name:
            add_status_var.set(tr("enter_file_name"))
            return
        if not key_val:
            add_status_var.set(tr("enter_api_key"))
            return

        # Sanitize: strip any path components and a trailing .txt if given
        safe_name = os.path.basename(raw_name).replace("/", "").replace("\\", "")
        if safe_name.lower().endswith(".txt"):
            safe_name = safe_name[:-4]
        if not safe_name:
            add_status_var.set(tr("invalid_file_name"))
            return

        filename = safe_name + ".txt"
        path = os.path.join(KEYS_DIR, filename)

        if os.path.exists(path):
            if not messagebox.askyesno(
                tr("overwrite_title"), trf("overwrite_msg", filename=filename), parent=win
            ):
                return

        if not model_val:
            model_val = DEFAULT_OPENAI_MODEL if service == "openai" else DEFAULT_DEEPSEEK_MODEL
        if not base_url_val:
            base_url_val = DEFAULT_OPENAI_BASE_URL if service == "openai" else DEFAULT_DEEPSEEK_BASE_URL

        try:
            saveKeyFileFull(filename, key_val, model_val, base_url_val)
            registerKeyFile(filename, service)
            # Saving is now treated as "use this one" — matches what most
            # people expect when they've just added a key, rather than
            # requiring a separate select-and-click-Use step afterward.
            if service == "openai":
                setOpenAIKeyFile(filename)
            else:
                setDeepSeekKeyFile(filename)
        except Exception as e:
            add_status_var.set(trf("could_not_save", e=e))
            return

        add_status_var.set(trf("saved_and_activated", filename=filename, model=model_val, url=base_url_val))
        filename_var.set("")
        key_var.set("")
        model_var.set("")
        base_url_var.set("")
        confirm_var.set(False)
        refreshLists()

    tk.Button(add_frame, text=tr("btn_save_key"), command=saveKey,
              bg="#4a86e8", fg="white").grid(row=9, column=0, columnspan=2, pady=(10, 0))

    # Status label reserved at the bottom of the whole window (shared by
    # both lists); each list's own buttons live directly under that list
    # instead, see below.
    active_status_var = tk.StringVar(value="")
    tk.Label(win, textvariable=active_status_var, font=("Arial", 9), fg="gray").pack(side="bottom", pady=(4, 10))

    # ── Active key selection ──
    lists_frame = tk.Frame(win)
    lists_frame.pack(side="top", fill="both", expand=True, padx=16, pady=(0, 6))

    openai_frame = tk.LabelFrame(lists_frame, text=tr("openai_keys_heading"), font=("Arial", 10, "bold"))
    openai_frame.pack(fill="both", expand=True, pady=(0, 8))
    # Button row packed side="bottom" FIRST within this frame, so it's
    # anchored directly under this list's box specifically, rather than
    # separately at the bottom of the whole window.
    openai_btns_row = tk.Frame(openai_frame)
    openai_btns_row.pack(side="bottom", pady=(4, 6))
    openai_listbox = tk.Listbox(openai_frame, height=5, exportselection=False)
    openai_listbox.pack(side="top", fill="both", expand=True, padx=8, pady=(6, 0))

    deepseek_frame = tk.LabelFrame(lists_frame, text=tr("deepseek_keys_heading"), font=("Arial", 10, "bold"))
    deepseek_frame.pack(fill="both", expand=True)
    deepseek_btns_row = tk.Frame(deepseek_frame)
    deepseek_btns_row.pack(side="bottom", pady=(4, 6))
    deepseek_listbox = tk.Listbox(deepseek_frame, height=5, exportselection=False)
    deepseek_listbox.pack(side="top", fill="both", expand=True, padx=8, pady=(6, 0))

    def useSelectedOpenAI():
        sel = openai_listbox.curselection()
        if not sel:
            return
        fn = listKeyFiles("openai")[sel[0]]
        try:
            setOpenAIKeyFile(fn)
            active_status_var.set(trf("now_using_openai", fn=fn, model=active_openai_model))
        except Exception as e:
            active_status_var.set(trf("could_not_load", fn=fn, e=e))
        refreshLists()

    def useSelectedDeepSeek():
        sel = deepseek_listbox.curselection()
        if not sel:
            return
        fn = listKeyFiles("deepseek")[sel[0]]
        try:
            setDeepSeekKeyFile(fn)
            active_status_var.set(trf("now_using_deepseek", fn=fn, model=active_deepseek_model))
        except Exception as e:
            active_status_var.set(trf("could_not_load", fn=fn, e=e))
        refreshLists()

    def editDetailsOpenAI():
        sel = openai_listbox.curselection()
        if not sel:
            return
        fn = listKeyFiles("openai")[sel[0]]
        current_model = loadKeyModel(fn, DEFAULT_OPENAI_MODEL)
        current_base  = loadKeyBaseURL(fn, DEFAULT_OPENAI_BASE_URL)

        new_model = simpledialog.askstring(
            tr("edit_model_dialog_title"), trf("edit_model_dialog_msg", fn=fn), initialvalue=current_model, parent=win
        )
        if new_model is None:
            return  # cancelled
        new_model = new_model.strip() or DEFAULT_OPENAI_MODEL

        new_base = simpledialog.askstring(
            tr("edit_base_url_dialog_title"),
            trf("edit_base_url_openai_msg", fn=fn),
            initialvalue=current_base, parent=win
        )
        if new_base is None:
            return  # cancelled
        new_base = new_base.strip()

        updateKeyDetails(fn, new_model, new_base)
        if fn == active_openai_key_file:
            setOpenAIKeyFile(fn)  # reloads key + model + base URL, rebuilds the client
            active_status_var.set(
                trf("updated_active_key", fn=fn, model=new_model, url=new_base or tr("default_word")))
        else:
            active_status_var.set(trf("updated_key", fn=fn, model=new_model, url=new_base or tr("default_word")))
        refreshLists()

    def editDetailsDeepSeek():
        sel = deepseek_listbox.curselection()
        if not sel:
            return
        fn = listKeyFiles("deepseek")[sel[0]]
        current_model = loadKeyModel(fn, DEFAULT_DEEPSEEK_MODEL)
        current_base  = loadKeyBaseURL(fn, DEFAULT_DEEPSEEK_BASE_URL)

        new_model = simpledialog.askstring(
            tr("edit_model_dialog_title"), trf("edit_model_dialog_msg", fn=fn), initialvalue=current_model, parent=win
        )
        if new_model is None:
            return  # cancelled
        new_model = new_model.strip() or DEFAULT_DEEPSEEK_MODEL

        new_base = simpledialog.askstring(
            tr("edit_base_url_dialog_title"),
            trf("edit_base_url_deepseek_msg", fn=fn, url=DEFAULT_DEEPSEEK_BASE_URL),
            initialvalue=current_base, parent=win
        )
        if new_base is None:
            return  # cancelled
        new_base = new_base.strip()

        updateKeyDetails(fn, new_model, new_base)
        if fn == active_deepseek_key_file:
            setDeepSeekKeyFile(fn)  # reloads key + model + base URL, rebuilds the client
            active_status_var.set(
                trf("updated_active_key", fn=fn, model=new_model, url=new_base or DEFAULT_DEEPSEEK_BASE_URL))
        else:
            active_status_var.set(
                trf("updated_key", fn=fn, model=new_model, url=new_base or DEFAULT_DEEPSEEK_BASE_URL))
        refreshLists()

    tk.Button(openai_btns_row, text=tr("btn_activate_selected"), command=useSelectedOpenAI).pack(side="left", padx=6)
    tk.Button(openai_btns_row, text=tr("btn_edit_model_url"), command=editDetailsOpenAI).pack(side="left", padx=6)

    tk.Button(deepseek_btns_row, text=tr("btn_activate_selected"), command=useSelectedDeepSeek).pack(side="left", padx=6)
    tk.Button(deepseek_btns_row, text=tr("btn_edit_model_url"), command=editDetailsDeepSeek).pack(side="left", padx=6)

    refreshLists()


# ── Control Logs window (Toplevel) ──────────────────────────────────────────────
def openControlLogsWindow(root):
    """Same idea as the Chat window, but for the experiment's control
    condition: whatever's typed here (or in Chat, or transcribed
    automatically) is sent to DeepSeek exactly as-is, with NO detected-
    emotion tag attached. Logged separately from the emotion-tagged chat so
    the two conditions don't mix, but both fire from the same message at the
    same time via sendToBothLogs."""
    global control_ui_update, control_status_set

    win = tk.Toplevel(root)
    win.title(tr("control_logs_title"))
    win.geometry("650x520")
    win.minsize(500, 380)

    tk.Label(win, text=tr("control_logs_header"), font=("Arial", 12, "bold")).pack(pady=10)
    tk.Label(win, text=tr("control_logs_desc"),
             font=("Arial", 9), fg="#555", wraplength=600, justify="left").pack(pady=(0, 6))

    entry_frame = tk.Frame(win)
    entry_frame.pack(side="bottom", fill="x", padx=20, pady=(4, 16))

    status_var = tk.StringVar(value="")
    tk.Label(win, textvariable=status_var, font=("Arial", 9), fg="gray").pack(side="bottom")

    convo_frame = tk.Frame(win)
    convo_frame.pack(side="top", fill="both", expand=True, padx=20, pady=(0, 10))

    scrollbar = tk.Scrollbar(convo_frame)
    scrollbar.pack(side="right", fill="y")

    convo_box = tk.Text(convo_frame, wrap="word", font=("Arial", 11), height=15,
                        yscrollcommand=scrollbar.set, state="disabled",
                        relief="flat", bg=win.cget("bg"))
    convo_box.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=convo_box.yview)

    def appendConvo(text):
        convo_box.config(state="normal")
        convo_box.insert("end", text + "\n\n")
        convo_box.see("end")
        convo_box.config(state="disabled")

    # Repopulate from whatever's already been said this session, so
    # reopening the window doesn't start blank.
    for line in control_log_history:
        appendConvo(line)

    entry_var = tk.StringVar()
    entry = tk.Entry(entry_frame, textvariable=entry_var, font=("Arial", 11))
    entry.pack(side="left", fill="x", expand=True, padx=(0, 8))

    def setStatus(text, busy):
        status_var.set(text)
        state = "disabled" if busy else "normal"
        send_btn.config(state=state)
        entry.config(state=state)
        # Note: deliberately NOT calling entry.focus_set() here — this can be
        # triggered by the other window's send or by the automatic transcript
        # pipeline, so it shouldn't steal keyboard focus from wherever the
        # user actually is.

    def sendMessage():
        user_text = entry_var.get().strip()
        if not user_text:
            return
        entry_var.set("")

        with emotion_lock:
            emo = current_emotion

        # Fans out to both Control Logs (untagged) and Chat (tagged) at once.
        sendToBothLogs(user_text, emo)

    send_btn = tk.Button(entry_frame, text=tr("btn_send"), command=sendMessage)
    send_btn.pack(side="left")
    entry.bind("<Return>", lambda e: sendMessage())

    # Register this window's live-update hooks so sendToBothLogs (called
    # from here, from Chat, or from the automatic transcript pipeline) can
    # push new lines/status in even if this window wasn't what triggered
    # the send.
    control_ui_update = appendConvo
    control_status_set = setStatus

    def on_close():
        global control_ui_update, control_status_set
        control_ui_update = None
        control_status_set = None
        win.destroy()

    win.protocol("WM_DELETE_WINDOW", on_close)

    win.lift()
    win.after(100, lambda: (win.focus_force(), entry.focus_set()))


# ── Settings window == the single Tk root for the whole app ────────────────────
def buildSettingsWindow(root):
    root.title(tr("settings_title"))
    root.geometry("600x520")

    tk.Label(root, text=tr("settings_title"), font=("Arial", 14, "bold")).pack(pady=14)

    # ── Language switcher ──
    lang_row = tk.Frame(root)
    lang_row.pack(pady=(0, 8))
    tk.Label(lang_row, text=tr("language_label"), font=("Arial", 9)).pack(side="left", padx=(0, 6))
    tk.Button(lang_row, text="EN", width=4,
              command=lambda: setLanguage("en", root)).pack(side="left", padx=2)
    tk.Button(lang_row, text="ES", width=4,
              command=lambda: setLanguage("es", root)).pack(side="left", padx=2)

    tk.Button(root, text=tr("btn_open_chat"),
              command=lambda: openChatWindow(root)).pack(pady=4)
    tk.Button(root, text=tr("btn_control_logs"),
              command=lambda: openControlLogsWindow(root)).pack(pady=4)
    tk.Button(root, text=tr("btn_script_window"),
              command=lambda: openReadingGuideWindow(root)).pack(pady=4)
    tk.Button(root, text=tr("btn_filter_emotions"),
              command=lambda: openEmotionFilterWindow(root, on_change=lambda s: trigger_note.set(
                  trf("recording_stops_on", emotions=(", ".join(sorted(emotionLabel(e) for e in s)) if s else tr("nothing_selected")))
              ))).pack(pady=4)
    tk.Button(root, text=tr("btn_model_selector"),
              command=lambda: openApiKeysWindow(root)).pack(pady=4)
    tk.Button(root, text=tr("btn_debug_override"),
              command=lambda: openDebugWindow(root)).pack(pady=4)

    # ── Camera control ──
    cam_btn_text = tk.StringVar(value=tr("btn_start_camera"))
    cam_status   = tk.StringVar(value=tr("camera_off"))

    def toggleCamera():
        with camera_lock:
            currently = camera_running
        if not currently:
            startCamera()
            cam_btn_text.set(tr("btn_stop_camera"))
            cam_status.set(tr("camera_running"))
        else:
            stopCamera()
            cam_btn_text.set(tr("btn_start_camera"))
            cam_status.set(tr("camera_off"))

    tk.Button(root, textvariable=cam_btn_text, command=toggleCamera,
              bg="#4a86e8", fg="white", font=("Arial", 11)).pack(pady=(16, 4))
    tk.Label(root, textvariable=cam_status, font=("Arial", 10), fg="gray").pack()

    # ── Recording control ──
    rec_btn_text = tk.StringVar(value=tr("btn_start_recording"))
    rec_status   = tk.StringVar(value=tr("status_idle"))

    def toggleRecording():
        with camera_lock:
            cam_on = camera_running
        if not cam_on:
            rec_status.set(tr("status_start_camera_first"))
            return
        with recording_lock:
            currently = is_recording
        if not currently:
            startRecording()
            rec_btn_text.set(tr("btn_stop_recording"))
            rec_status.set(tr("status_recording"))
        else:
            stopRecording()
            rec_btn_text.set(tr("btn_start_recording"))
            rec_status.set(tr("status_idle"))

    tk.Button(root, textvariable=rec_btn_text, command=toggleRecording,
              bg="#969696", fg="white", font=("Arial", 11)).pack(pady=10)
    tk.Label(root, textvariable=rec_status, font=("Arial", 10), fg="gray").pack()

    emotion_display = tk.StringVar(value=trf("detected_emotion", emo="—"))
    tk.Label(root, textvariable=emotion_display, font=("Arial", 11)).pack(pady=12)

    trigger_note = tk.StringVar(
        value=trf("recording_stops_on", emotions=(", ".join(sorted(emotionLabel(e) for e in getTriggerEmotions())) or tr("nothing_selected")))
    )
    tk.Label(root, textvariable=trigger_note, font=("Arial", 9), fg="#555").pack()

    def pollState():
        if app_stop_event.is_set():
            return  # window is closing, stop polling

        with emotion_lock:
            emo = current_emotion
        emotion_display.set(trf("detected_emotion", emo=emotionLabel(emo)))

        with recording_lock:
            still_rec = is_recording
        if not still_rec and rec_btn_text.get() == tr("btn_stop_recording"):
            rec_btn_text.set(tr("btn_start_recording"))
            rec_status.set(tr("status_stopped_processing"))

        with camera_lock:
            cam_on = camera_running
        if not cam_on and cam_btn_text.get() == tr("btn_stop_camera"):
            cam_btn_text.set(tr("btn_start_camera"))
            cam_status.set(tr("camera_off"))

        root.after(500, pollState)

    pollState()

    # ── Clean shutdown ──
    def cleanupTempFiles():
        """Deletes recorded audio and camera frame/temp files on exit.
        Leaves the persistent logs in ./logs and the saved API keys in
        ./extras alone — only the transient working files get removed."""
        try:
            if os.path.exists(OUTPUT_FILE):
                os.remove(OUTPUT_FILE)
        except OSError as e:
            print(f"[Shutdown] Could not remove '{OUTPUT_FILE}': {e}")

        for folder in (LIBREFACE_FRAME_DIR, LIBREFACE_TEMP_DIR):
            try:
                if os.path.isdir(folder):
                    shutil.rmtree(folder)
            except OSError as e:
                print(f"[Shutdown] Could not remove '{folder}': {e}")

        print("[Shutdown] Temporary frames and recordings cleaned up.")

    def on_closing():
        print("[Shutdown] Stopping background threads…")
        app_stop_event.set()
        stopCamera()
        stopRecording()

        # Give the background threads a moment to notice the stop signals
        # and release the camera / audio device before we tear down Tk.
        if camera_thread is not None and camera_thread.is_alive():
            camera_thread.join(timeout=2.0)
        if audio_thread is not None and audio_thread.is_alive():
            audio_thread.join(timeout=2.0)

        cleanupTempFiles()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_closing)


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    global app_root
    root = tk.Tk()
    app_root = root
    buildSettingsWindow(root)
    root.mainloop()

if __name__ == "__main__":
    main()