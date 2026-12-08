#!/usr/bin/env python3
"""
Jarvis PC server (Gemini AI + Local File Explorer + Web Search + ONNX + Hermes MQTT).

Start:   python server.py
Open:    http://127.0.0.1:8765
"""
import json
import os
import re
import secrets
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import subprocess
import urllib.request
import io
import wave
try:
    from piper_tts import PiperVoice
except ImportError:
    from piper import PiperVoice
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:
    np = None
    ort = None

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS  # type: ignore
    except ImportError:
        DDGS = None

try:
    import paho.mqtt.client as mqtt
except ImportError:
    mqtt = None

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("JARVIS_ROOT", str(Path.home()))).resolve()
PORT = int(os.environ.get("JARVIS_PORT", "8765"))
MAX_DEPTH = int(os.environ.get("JARVIS_DEPTH", "6"))
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
TOKEN = os.environ.get("JARVIS_TOKEN") or secrets.token_urlsafe(24)

ONNX_MODEL = os.environ.get("ONNX_MODEL_PATH", str(HERE / "models" / "jarvis.onnx"))
ENABLE_HERMES = os.environ.get("ENABLE_HERMES", "0") == "1"
MQTT_BROKER = os.environ.get("MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
HERMES_SITE_ID = os.environ.get("HERMES_SITE_ID", "default")

MAX_INDEX = 30000
MAX_GRAPH = 3000
SKIP = {
    "appdata", "$recycle.bin", "system volume information", "node_modules",
    "__pycache__", "windows", "program files", "program files (x86)", "programdata",
}

index = []
lock = threading.Lock()
CHAT_HISTORY = deque(maxlen=16)


# ---------------------------------------------------------------- Index
def scan():
    items = []
    queue = deque([(ROOT, 0)])
    while queue and len(items) < MAX_INDEX:
        folder, depth = queue.popleft()
        try:
            entries = sorted(os.scandir(folder), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower()))
        except OSError:
            continue
        for e in entries:
            name = e.name
            if name.startswith(".") or name.lower() in SKIP:
                continue
            try:
                if e.is_symlink():
                    continue
                is_dir = e.is_dir(follow_symlinks=False)
                size = 0 if is_dir else e.stat().st_size
            except OSError:
                continue
            rel = Path(e.path).relative_to(ROOT).as_posix()
            items.append({
                "id": rel,
                "name": name,
                "dir": is_dir,
                "ext": "" if is_dir else os.path.splitext(name)[1].lower().lstrip("."),
                "parent": rel.rsplit("/", 1)[0] if "/" in rel else "",
                "size": size,
            })
            if is_dir and depth + 1 < MAX_DEPTH:
                queue.append((Path(e.path), depth + 1))
            if len(items) >= MAX_INDEX:
                break
    with lock:
        index[:] = items


# ---------------------------------------------------------------- File operations
class Ask(Exception):
    """Frage oder Hinweis an den Nutzer."""


def safe(rel):
    p = (ROOT / (rel or "")).resolve()
    if p != ROOT and ROOT not in p.parents:
        raise Ask("Dieser Pfad liegt außerhalb meines erlaubten Bereichs.")
    return p


def clean_name(name):
    name = str(name).strip().strip("\"'“”„")
    if not name or name in (".", "..") or re.search(r'[\\/:*?"<>|]', name):
        raise Ask("Dieser Name ist nicht erlaubt (keine Zeichen wie / \\ : * ? \" < > |).")
    return name


def rel_of(p):
    r = p.relative_to(ROOT).as_posix()
    return "" if r == "." else r


def find(query, want_dir=None):
    q = str(query).strip().strip("\"'“”„").lower()
    if not q:
        return []
    with lock:
        items = list(index)
    exact = [i for i in items if i["name"].lower() == q or os.path.splitext(i["name"])[0].lower() == q]
    part = [i for i in items if q in i["name"].lower()]
    res = exact or part
    if want_dir is not None:
        res = [i for i in res if i["dir"] == want_dir]
    res.sort(key=lambda i: (i["id"].count("/"), len(i["name"])))
    return res


def pick(query, want_dir=None, what="Eintrag"):
    res = find(query, want_dir)
    if not res:
        raise Ask(f"Ich konnte keinen {what} mit dem Namen „{str(query).strip()}“ finden.")
    top = [r for r in res if r["id"].count("/") == res[0]["id"].count("/")]
    if len(top) > 1 and top[0]["name"].lower() != str(query).strip().lower():
        opts = "; ".join(r["id"] for r in top[:3])
        raise Ask(f"„{str(query).strip()}“ ist nicht eindeutig: {opts}. Welchen meinst du?")
    return res[0]


def pick_dir(query):
    if str(query).strip().lower() in ("", "root", "hauptordner", "main folder", "home", "desktop"):
        if str(query).strip().lower() == "desktop":
            res = find("Desktop", True)
            if res:
                return res[0]["id"]
        return ""
    return pick(query, True, "Ordner")["id"]


def make_folder(parent_rel, name):
    name = clean_name(name)
    target = safe(parent_rel) / name
    if target.exists():
        raise Ask(f"Der Ordner „{name}“ existiert dort bereits.")
    target.mkdir(parents=False)
    return rel_of(target)


def make_file(parent_rel, name, content=""):
    name = clean_name(name)
    if "." not in name:
        name += ".txt"
    target = safe(parent_rel) / name
    if target.exists():
        raise Ask(f"Die Datei „{name}“ existiert dort bereits. Ich überschreibe keine Dateien.")
    target.write_text(content or "", encoding="utf-8")
    return rel_of(target)


def move(src_rel, dst_dir_rel):
    src = safe(src_rel)
    dst_dir = safe(dst_dir_rel)
    if not dst_dir.is_dir():
        raise Ask("Das Ziel ist kein Ordner.")
    if src == dst_dir or src in dst_dir.parents:
        raise Ask("Ein Ordner kann nicht in sich selbst verschoben werden.")
    target = dst_dir / src.name
    if target.exists():
        raise Ask(f"Im Zielordner gibt es schon „{src.name}“.")
    src.rename(target)
    return rel_of(target)


def rename(src_rel, new_name):
    src = safe(src_rel)
    new_name = clean_name(new_name)
    target = src.with_name(new_name)
    if target.exists():
        raise Ask(f"„{new_name}“ existiert bereits.")
    src.rename(target)
    return rel_of(target)


# ---------------------------------------------------------------- ONNX & Web
class OnnxRunner:
    def __init__(self, model_path):
        self.session = None
        self.input_name = None
        self.input_shape = None
        self.input_dtype = None
        if ort is None or np is None or not model_path or not os.path.exists(model_path):
            return
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        self.input_dtype = inp.type

    def run(self):
        if self.session is None:
            return None
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in (self.input_shape or [1, 16])]
        dtype = np.float32 if "float" in str(self.input_dtype) else np.int64
        features = np.zeros(shape, dtype=dtype)
        out = self.session.run(None, {self.input_name: features})[0]
        max_val = float(np.max(out)) if out.size > 0 else 0.0
        return f"ONNX-Inferenz abgeschlossen (Output-Shape {list(out.shape)}, Maximalwert {max_val:.4f})."


onnx_runner = OnnxRunner(ONNX_MODEL)


def search_web(query, max_results=3):
    q = query.strip()
    if not q:
        return ""
    if DDGS is not None:
        try:
            results = list(DDGS().text(q, max_results=max_results))
            snippets = [f"{(r.get('title') or '').strip()}: {(r.get('body') or '').strip()}" for r in results]
            merged = " ".join(s.strip(": ") for s in snippets if s.strip(": "))
            if merged:
                return merged[:800]
        except Exception:
            pass
    try:
        url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote(q) + "&format=json&no_html=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode("utf-8"))
        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            return abstract[:800]
    except Exception:
        pass
    return ""


def fetch_page(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            raw = r.read().decode("utf-8", errors="ignore")
        plain = re.sub(r"<[^>]+>", " ", raw)
        plain = re.sub(r"\s+", " ", plain).strip()
        return plain[:800]
    except Exception as e:
        return f"Fehler beim Laden der Seite: {e}"

# ---------------------------------------------------------------- CALLS

PHONE_CONTACTS = {
    # "me": "+43...", number if I want
}

def call_phone(target):
    raw = str(target).strip()
    number = PHONE_CONTACTS.get(raw.lower(), raw)
    if not re.fullmatch(r"\+?[0-9\s\-/]{5,20}", number):
        return f"I don't have a valid phone number for '{target}'."
    # Hier hängst du entweder deinen Webhook (z. B. Home Assistant / Kurzbefehl)
    # oder deinen Twilio-API-Call ein:
    return f"Call request prepared for {number} (connect your webhook or telephony provider in call_phone())."

# ---------------------------------------------------------------- APPS

ALLOWED_APPS = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "vscode": "code",
    "explorer": "explorer.exe",
    "chrome": "chrome.exe",
    # Eigene Pfade kannst du hier ergänzen, z. B.:
    # "spotify": r"C:\Users\...\Spotify.exe",
}

def open_app(app_name):
    key = str(app_name).strip().lower()
    if not key:
        return "Please tell me which application to open."
    target = ALLOWED_APPS.get(key)
    if not target:
        # Optional: .lnk Verknüpfungen in einem eigenen Ordner durchsuchen
        apps_dir = HERE / "apps"
        if apps_dir.is_dir():
            for lnk in apps_dir.glob("*.lnk"):
                if lnk.stem.lower() == key:
                    target = str(lnk)
                    break
    if not target:
        return f"'{app_name}' is not in my allowed apps list yet."
    try:
        if target.endswith(".exe") or target.endswith(".lnk") or os.path.isabs(target):
            os.startfile(target)
        else:
            subprocess.Popen([target], shell=False)
        return f"Opening {app_name}."
    except Exception as e:
        return f"Could not open {app_name}: {e}"

# ---------------------------------------------------------------- Gemini AI Brain
SYSTEM_PROMPT = (
    "You are JARVIS, an intelligent, calm, concise, and helpful AI assistant on the user's PC "
    "(similar to ChatGPT or Gemini), with direct access to the local file system, web search, and ONNX models.\n"
    "Ignore wake words like 'Hey Jarvis' or 'Jarvis' at the start of a sentence.\n"
    "Always reply in English and output ONLY a single JSON object.\n\n"
    "Choose exactly one 'action':\n"
    '1. "chat": For all general questions, math (e.g. "what is 2+2" -> reply naturally like "2 plus 2 is 4."), '
    'explanations, ideas, coding help, or conversation. Field: "reply".\n'
    '2. "web": ONLY when up-to-date online information is needed (today\'s weather, current news, live scores, current prices) '
    'or the user explicitly asks to search the web. Field: "query".\n'
    '3. "search": When the user wants to find a local file or folder on their PC. Field: "query".\n'
    '4. "create_folder": When the user wants to create a new folder. Fields: "name", optional "location".\n'
    '5. "create_file": When the user wants to create a new file. Fields: "name", optional "location", optional "content".\n'
    '6. "move": Move a file or folder. Fields: "source", "destination".\n'
    '7. "rename": Rename a file or folder. Fields: "source", "new_name".\n'
    '8. "onnx": When the user wants to run the ONNX model.\n'
    '9. "open_app": When the user wants to open an application on the PC (optionally with a web search or URL). '
    'Fields: "app" (e.g. "chrome", "edge", "vscode", "notepad", "calculator"), '
    'optional "query" (search terms to open in the browser, e.g. "best mechanical keyboards"), '
    'optional "url" (direct web address).\n\n'
    '"Never invent file names or paths. Never delete files (if asked to delete, use \'chat\' and explain you cannot delete files)."'
    "Never invent file names or paths. Never delete files (if asked to delete, use 'chat' and explain you cannot delete files)."
)

TTS_ONNX_PATH = os.environ.get("TTS_ONNX_PATH", str(HERE / "models" / "voice" / "jarvis.onnx"))
tts_voice = PiperVoice.load(TTS_ONNX_PATH) if os.path.exists(TTS_ONNX_PATH) else None

def synthesize_wav(text: str) -> bytes:
    if not tts_voice or not text.strip():
        return b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        tts_voice.synthesize_wav(text.strip(), wav_file)
    return buf.getvalue()

DEEPGRAM_KEY = os.environ.get("DEEPGRAM_API_KEY", "API_KEY").strip()
ELEVENLABS_KEY = os.environ.get("ELEVENLABS_API_KEY", "API_KEY").strip()
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "ID_LINK").strip()


def transcribe_deepgram(audio_bytes: bytes, content_type: str = "audio/webm") -> str:
    if not DEEPGRAM_KEY or not audio_bytes:
        return ""
    url = "https://api.deepgram.com/v1/listen?model=nova-2&language=en&smart_format=true"
    req = urllib.request.Request(
        url,
        data=audio_bytes,
        headers={
            "Authorization": f"Token {DEEPGRAM_KEY}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return (
        payload.get("results", {})
        .get("channels", [{}])[0]
        .get("alternatives", [{}])[0]
        .get("transcript", "")
        .strip()
    )


def synthesize_elevenlabs(text: str) -> bytes:
    if not ELEVENLABS_KEY or not text.strip():
        return b""
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    body = json.dumps({
        "text": text.strip(),
        "model_id": "eleven_turbo_v2_5",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "xi-api-key": ELEVENLABS_KEY,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def call_gemini_api(contents, system_text=None, json_mode=True):
    body = {"contents": contents}
    if system_text:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}
    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}

    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_KEY},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def ask_gemini_intent(text):
    contents = []
    for role, msg in CHAT_HISTORY:
        contents.append({"role": role, "parts": [{"text": msg}]})
    contents.append({"role": "user", "parts": [{"text": text}]})

    raw = call_gemini_api(contents, system_text=SYSTEM_PROMPT, json_mode=True)
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    intent = json.loads(cleaned)
    if isinstance(intent, list):
        intent = intent[0]
    return intent


def summarize_web(question, snippets):
    if not snippets:
        return "Ich habe dazu im Internet leider keine aktuellen Informationen gefunden."
    if not GEMINI_KEY:
        return snippets[:450]
    prompt = (
        f"Nutzerfrage: {question}\n"
        f"Suchergebnisse aus dem Web:\n{snippets}\n\n"
        "Antworte dem Nutzer natürlich, freundlich und präzise auf Deutsch anhand dieser Ergebnisse."
    )
    try:
        return call_gemini_api([{"role": "user", "parts": [{"text": prompt}]}], json_mode=False)
    except Exception:
        return snippets[:450]


def done(reply, focus=None, refresh=False, source="jarvis"):
    out = {"reply": reply, "source": source}
    if focus is not None:
        out["action"] = {"type": "focus", "id": focus}
    if refresh:
        out["refresh"] = True
    return out


def execute(i, original_text):
    act = str(i.get("action", "")).lower()
    try:
        if act == "chat":
            reply = str(i.get("reply") or "").strip()
            return done(reply or "How can I help you?", source="gemini")

        if act == "web":
            url_match = re.search(r"(https?://\S+)", original_text)
            if url_match:
                page = fetch_page(url_match.group(1))
                return done(summarize_web(original_text, page), source="web")
            q = str(i.get("query") or original_text).strip()
            snippets = search_web(q)
            return done(summarize_web(original_text, snippets), source="web")

        if act == "search":
            q = str(i.get("query") or "").strip()
            res = find(q)
            if not res:
                return done(f"I couldn't find any file or folder matching \"{q}\".", source="file system")
            first = res[0]
            more = f" Other matches: {'; '.join(r['id'] for r in res[1:3])}." if len(res) > 1 else ""
            return done(f"Found it: /{first['id']}.{more}", first["id"], source="file system")
        
        if act == "open_app":
            return done(open_app(i.get("app", "")), source="system")

        if act == "create_folder":
            parent = pick_dir(i["location"]) if i.get("location") else ""
            new = make_folder(parent, i.get("name", ""))
            scan()
            loc_info = f" in /{parent}" if parent else ""
            return done(f"Folder \"{Path(new).name}\" created{loc_info}.", new, True, "file system")

        if act == "create_file":
            parent = pick_dir(i["location"]) if i.get("location") else ""
            content = str(i.get("content") or "")
            new = make_file(parent, i.get("name", ""), content)
            scan()
            loc_info = f" in /{parent}" if parent else ""
            return done(f"File \"{Path(new).name}\" created{loc_info}.", new, True, "file system")

        if act == "move":
            src = pick(i.get("source", ""))
            dst = pick_dir(i.get("destination", ""))
            new = move(src["id"], dst)
            scan()
            return done(f"Done. \"{src['name']}\" is now in {('/' + dst) if dst else 'the main folder'}.", new, True, "file system")

        if act == "rename":
            src = pick(i.get("source", ""))
            new = rename(src["id"], i.get("new_name", ""))
            scan()
            return done(f"Renamed to \"{Path(new).name}\".", new, True, "file system")

        if act == "onnx":
            res = onnx_runner.run()
            return done(res or f"No ONNX model loaded at {ONNX_MODEL}.", source="onnx")

    except Ask as a:
        return done(str(a), source="file system")
    except OSError as e:
        return done(f"That didn't work: {e.strerror or e}", source="file system")
    return None


def command(text):
    text = text.strip()
    if not text:
        return done("Ja? Wie kann ich dir helfen?", source="jarvis")

    def _finish(res):
        if res and res.get("reply"):
            CHAT_HISTORY.append(("user", text))
            CHAT_HISTORY.append(("model", res["reply"]))
        return res

    if not GEMINI_KEY:
        return _finish(
            done(
                "Es ist kein GEMINI_API_KEY gesetzt. Bitte setze die Umgebungsvariable GEMINI_API_KEY und starte den Server neu.",
                source="jarvis",
            )
        )

    try:
        intent = ask_gemini_intent(text)
        out = execute(intent, text)
        if out:
            return _finish(out)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        print(f"Gemini HTTP {e.code}: {err_body}")
        return _finish(done(f"Gemini API Fehler ({e.code}): Bitte prüfe deinen API-Key oder das Modell ({GEMINI_MODEL}).", source="gemini"))
    except Exception as e:
        print("Gemini Fehler:", e)
        return _finish(done(f"Verbindungsfehler zu Gemini: {e}", source="gemini"))

    return _finish(done("Entschuldigung, das habe ich gerade nicht verstanden.", source="gemini"))


# ---------------------------------------------------------------- Optional Hermes MQTT
def start_hermes():
    if not ENABLE_HERMES or mqtt is None:
        return
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def on_connect(c, _u, _f, rc, _p):
        print(f"Hermes MQTT verbunden ({MQTT_BROKER}:{MQTT_PORT}, rc={rc})")
        c.subscribe("hermes/asr/textCaptured")
        c.subscribe("hermes/hotword/+/detected")

    def say(text, session_id=None):
        payload = {"siteId": HERMES_SITE_ID, "sessionId": session_id or str(uuid.uuid4()), "text": text, "lang": "de"}
        client.publish("hermes/tts/say", json.dumps(payload))

    def on_message(_c, _u, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if payload.get("siteId", HERMES_SITE_ID) != HERMES_SITE_ID:
            return
        if msg.topic.startswith("hermes/hotword/") and msg.topic.endswith("/detected"):
            say("Ja?", payload.get("sessionId"))
        elif msg.topic == "hermes/asr/textCaptured":
            txt = (payload.get("text") or "").strip()
            if txt:
                res = command(txt)
                if res.get("reply"):
                    say(res["reply"], payload.get("sessionId"))

    client.on_connect = on_connect
    client.on_message = on_message

    def _worker():
        try:
            client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
            client.loop_forever()
        except Exception as e:
            print(f"Hermes MQTT nicht erreichbar ({e}) – HTTP-Server läuft weiter.")

    threading.Thread(target=_worker, daemon=True).start()


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def guard(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self.send(403, b"{}")
            return False
        if self.path.startswith("/api/") and self.headers.get("X-Jarvis-Token") != TOKEN:
            self.send(401, b'{"error":"token"}')
            return False
        return True

    def do_GET(self):
        if not self.guard():
            return
        u = urlparse(self.path)
        if u.path == "/":
            html = (HERE / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", TOKEN).replace("__ROOT__", ROOT.name or str(ROOT))
            return self.send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        if u.path == "/api/graph":
            if "rescan=1" in (u.query or ""):
                scan()
            with lock:
                nodes = index[:MAX_GRAPH]
                total = len(index)
            return self.send(200, json.dumps({"root": ROOT.name or str(ROOT), "nodes": nodes, "total": total}).encode("utf-8"))
        self.send(404, b"{}")

    def do_POST(self):
        if not self.guard():
            return
        if self.path == "/api/stt":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                audio_bytes = self.rfile.read(length)
                ctype = self.headers.get("Content-Type", "audio/webm")
                text = transcribe_deepgram(audio_bytes, ctype)
                return self.send(200, json.dumps({"text": text}).encode("utf-8"))
            except urllib.error.HTTPError as e:
                err = e.read().decode("utf-8", errors="ignore")
                print(f"Deepgram STT HTTP {e.code}: {err}")
                return self.send(500, json.dumps({"error": f"Deepgram {e.code}: {err}"}).encode("utf-8"))
            except Exception as e:
                print(f"Deepgram STT error: {e}")
                return self.send(500, json.dumps({"error": str(e)}).encode("utf-8"))

        if self.path == "/api/tts":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                mp3_bytes = synthesize_elevenlabs(str(data.get("text", "")))
                if not mp3_bytes:
                    return self.send(404, b"{}")
                return self.send(200, mp3_bytes, "audio/mpeg")
            except urllib.error.HTTPError as e:
                err = e.read().decode("utf-8", errors="ignore")
                print(f"ElevenLabs TTS HTTP {e.code}: {err}")
                return self.send(500, json.dumps({"error": f"ElevenLabs {e.code}: {err}"}).encode("utf-8"))
            except Exception as e:
                print(f"ElevenLabs TTS error: {e}")
                return self.send(500, json.dumps({"error": str(e)}).encode("utf-8"))

        if self.path == "/api/chat":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                out = command(str(data.get("message", "")))
            except Exception as e:
                out = {"reply": f"Fehler: {e}"}
            return self.send(200, json.dumps(out).encode("utf-8"))

        self.send(404, b"{}")


if __name__ == "__main__":
    print(f"Scanning {ROOT} ...")
    scan()
    print(f"{len(index)} entries found.")
    print("Gemini:", f"on ({GEMINI_MODEL})" if GEMINI_KEY else "OFF (bitte GEMINI_API_KEY setzen!)")
    print("ONNX:", "loaded" if onnx_runner.session else f"off ({ONNX_MODEL})")
    print("Deepgram:", "on" if DEEPGRAM_KEY else "OFF")
    print("ElevenLabs:", f"on ({ELEVENLABS_VOICE_ID})" if ELEVENLABS_KEY else "OFF")
    print(f"Jarvis is running: http://127.0.0.1:{PORT}")
    print("Reachable from this computer only, and only inside:", ROOT)
    start_hermes()
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Jarvis...")
    finally:
        httpd.server_close()