import ast
import json
import logging
import math
import operator
import os
import re
import uuid
from typing import Optional

import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt
import requests
from duckduckgo_search import DDGS

# Logging konfigurieren
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("JarvisHermes")

# --- Konfiguration ---
MQTT_BROKER = os.getenv("MQTT_BROKER", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
SITE_ID = os.getenv("HERMES_SITE_ID", "default")
WAKE_WORD = "jarvis"
ONNX_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "models/jarvis_classifier.onnx")


# --- 1. Sichere Berechnungen ---
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "log": math.log10,
    "ln": math.log,
    "abs": abs,
    "round": round,
}


def _eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id.lower()
        if func_name in SAFE_FUNCTIONS and len(node.args) == 1:
            return SAFE_FUNCTIONS[func_name](_eval_ast(node.args[0]))
    raise ValueError("Nicht unterstützter mathematischer Ausdruck.")


def berechne_ausdruck(text: str) -> Optional[str]:
    """Extrahiert und berechnet einen mathematischen Ausdruck aus dem Text."""
    # Einfache Sprachersetzungen
    cleaned = text.lower().replace(",", ".")
    cleaned = cleaned.replace("hoch", "**").replace("^", "**")
    cleaned = cleaned.replace("mal", "*").replace("geteilt durch", "/")

    # Nach einem mathematischen Teil suchen
    match = re.search(r"([0-9\.\+\-\*\/\(\)\s]+|(?:sin|cos|tan|sqrt|log|ln|abs|round)\s*\([^)]+\))", cleaned)
    if not match:
        return None

    expr = match.group(1).strip()
    # Nur berechnen, wenn mindestens ein Operator oder eine Funktion enthalten ist
    if not any(op in expr for op in ["+", "-", "*", "/", "**", "("]):
        return None

    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_ast(tree.body)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        elif isinstance(result, float):
            result = round(result, 6)
        return f"Das Ergebnis von {expr} lautet {result}."
    except Exception as exc:
        logger.debug("Berechnung fehlgeschlagen für '%s': %s", expr, exc)
        return None


# --- 2. ONNX-Modell-Wrapper ---
class OnnxEngine:
    """Lädt ein ONNX-Modell und führt Inferenzen aus."""

    def __init__(self, model_path: str):
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        self.input_shape = None
        self.input_dtype = None

        if model_path and os.path.exists(model_path):
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                model_path,
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            self.input_shape = inp.shape
            self.input_dtype = inp.type
            logger.info("ONNX-Modell geladen: %s (Input: %s, Shape: %s)", model_path, self.input_name, self.input_shape)
        else:
            logger.warning("Keine ONNX-Datei unter '%s' gefunden – ONNX-Inferenz läuft im Dummy-Modus.", model_path)

    def predict(self, features: Optional[np.ndarray] = None) -> dict:
        if self.session is None:
            return {"status": "no_model", "score": 0.0}

        if features is None:
            # Beispiel-Dummy-Tensor anhand der Modell-Shape erzeugen
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in (self.input_shape or [1, 16])]
            dtype = np.float32 if "float" in str(self.input_dtype) else np.int64
            features = np.zeros(shape, dtype=dtype)

        outputs = self.session.run(None, {self.input_name: features})
        first_out = outputs[0]
        return {
            "status": "ok",
            "output_shape": list(first_out.shape),
            "max_value": float(np.max(first_out)) if first_out.size > 0 else 0.0,
        }


# --- 3. Internet-Suche ---
def suche_im_internet(query: str, max_results: int = 3) -> str:
    """Durchsucht das Internet nach aktuellen Informationen und fasst Treffer zusammen."""
    try:
        results = list(DDGS().text(query, max_results=max_results))
        if not results:
            return f"Ich habe im Internet leider keine Ergebnisse zu '{query}' gefunden."

        snippets = []
        for item in results:
            title = item.get("title", "").strip()
            body = item.get("body", "").strip()
            if title or body:
                snippets.append(f"{title}: {body}")

        antwort = " ".join(snippets)
        # Für Sprachausgabe (TTS) auf eine handliche Länge kürzen
        return antwort[:500] if antwort else f"Keine verwertbaren Inhalte zu '{query}' gefunden."
    except Exception as exc:
        logger.error("Fehler bei der Internetsuche: %s", exc)
        return "Bei der Internetsuche ist ein Fehler aufgetreten."


def fetch_url_text(url: str) -> str:
    """Ruft den Textinhalt einer direkten URL ab."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "JarvisHermesBot/1.0"})
        resp.raise_for_status()
        plain = re.sub(r"<[^>]+>", " ", resp.text)
        plain = re.sub(r"\s+", " ", plain).strip()
        return plain[:400] if plain else "Die Seite enthält keinen lesbaren Text."
    except Exception as exc:
        logger.error("Fehler beim Abrufen von %s: %s", url, exc)
        return "Ich konnte die Webseite nicht abrufen."


# --- 4. Jarvis + Hermes MQTT Controller ---
class JarvisHermesAssistant:
    def __init__(self, broker: str, port: int, site_id: str, onnx_engine: OnnxEngine):
        self.broker = broker
        self.port = port
        self.site_id = site_id
        self.onnx = onnx_engine
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties):
        logger.info("Verbunden mit MQTT-Broker %s:%s (Code: %s)", self.broker, self.port, reason_code)
        # Hermes ASR-Transkriptionen sowie Hotword-Events abonnieren
        client.subscribe("hermes/asr/textCaptured")
        client.subscribe("hermes/hotword/+/detected")

    def say(self, text: str, session_id: Optional[str] = None):
        """Sendet einen Text über das Hermes-TTS-Protokoll zur Sprachausgabe."""
        logger.info("Jarvis spricht: %s", text)
        payload = {
            "siteId": self.site_id,
            "sessionId": session_id or str(uuid.uuid4()),
            "text": text,
            "lang": "de",
        }
        self.client.publish("hermes/tts/say", json.dumps(payload))

    def handle_command(self, text: str, session_id: Optional[str] = None):
        lower = text.lower().strip()

        # Optionales Wake-Word prüfen, falls ASR ohne vorgeschaltetes Hotword läuft
        if WAKE_WORD in lower:
            lower = lower.split(WAKE_WORD, 1)[-1].strip(" ,.:!?")

        if not lower:
            self.say("Ja, wie kann ich helfen?", session_id)
            return

        # A) ONNX-Modell ausführen
        if "onnx" in lower or "modell" in lower:
            pred = self.onnx.predict()
            if pred["status"] == "ok":
                self.say(
                    f"ONNX-Inferenz abgeschlossen. Output-Shape {pred['output_shape']}, Maximalwert {pred['max_value']:.4f}.",
                    session_id,
                )
            else:
                self.say("Es ist aktuell keine gültige ONNX-Datei geladen.", session_id)
            return

        # B) Berechnung prüfen
        calc_result = berechne_ausdruck(lower)
        if calc_result:
            self.say(calc_result, session_id)
            return

        # C) Direkte URL oder Internetsuche
        url_match = re.search(r"(https?://\S+)", text)
        if url_match:
            self.say(fetch_url_text(url_match.group(1)), session_id)
            return

        if any(kw in lower for kw in ["suche", "such", "google", "internet", "wer ist", "was ist", "aktuell", "news"]):
            query = re.sub(r"^(jarvis,?\s*)?(suche nach|such nach|suche|such|google nach|im internet nach)\s*", "", lower).strip()
            self.say(suche_im_internet(query or lower), session_id)
            return

        # Fallback: Websuche für allgemeine Fragen
        self.say(suche_im_internet(lower), session_id)

    def on_message(self, client, userdata, msg):
        topic = msg.topic
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return

        site_id = payload.get("siteId", self.site_id)
        if site_id != self.site_id:
            return

        if topic.startswith("hermes/hotword/") and topic.endswith("/detected"):
            logger.info("Hotword erkannt auf Site '%s'", site_id)
            self.say("Ja?", payload.get("sessionId"))

        elif topic == "hermes/asr/textCaptured":
            text = (payload.get("text") or "").strip()
            session_id = payload.get("sessionId")
            if text:
                logger.info("Erkannter Text: '%s'", text)
                self.handle_command(text, session_id)

    def start(self):
        self.client.connect(self.broker, self.port, keepalive=60)
        self.client.loop_forever()


if __name__ == "__main__":
    engine = OnnxEngine(ONNX_MODEL_PATH)
    assistant = JarvisHermesAssistant(
        broker=MQTT_BROKER,
        port=MQTT_PORT,
        site_id=SITE_ID,
        onnx_engine=engine,
    )
    logger.info("Starte Jarvis Hermes Assistant...")
    assistant.start()