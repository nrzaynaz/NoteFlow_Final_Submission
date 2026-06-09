"""
Entity 2: Headless ML feedback engine.

This program does not open a visual window. It receives audio features from
sensing_practice.py, classifies the current note state, and sends the feedback
back to the practice interface through OSC.
"""

import os
import queue
import threading

import joblib
import numpy as np
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import ThreadingOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient


MODEL_PATH = "model.pkl"

ML_LISTEN_IP = "127.0.0.1"
ML_LISTEN_PORT = 9000

SENSING_IP = "127.0.0.1"
SENSING_PORT = 9001

MIN_VOLUME = 0.0005
MAX_STABILITY = 0.08

feature_queue = queue.Queue()
feedback_client = SimpleUDPClient(SENSING_IP, SENSING_PORT)


def features_handler(address, note_index, expected_freq, detected_freq, pitch_error, volume, stability):
    feature_queue.put([
        int(note_index),
        float(expected_freq),
        float(detected_freq),
        float(pitch_error),
        float(volume),
        float(stability),
    ])


def start_feature_server():
    dispatcher = Dispatcher()
    dispatcher.map("/violin/features", features_handler)

    server = ThreadingOSCUDPServer((ML_LISTEN_IP, ML_LISTEN_PORT), dispatcher)
    print(f"[ML] Listening for audio features on {ML_LISTEN_IP}:{ML_LISTEN_PORT}")
    server.serve_forever()


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("model.pkl not found. Run python train_model.py first.")

    return joblib.load(MODEL_PATH)


def get_model_confidence(model, features):
    if not hasattr(model, "predict_proba"):
        return 1.0

    try:
        probabilities = model.predict_proba(features)[0]
        return float(np.max(probabilities))
    except Exception:
        return 1.0


def classify_loop():
    model = load_model()
    print("[ML] Model loaded. Running without a renderer window.")

    while True:
        note_index, expected_freq, detected_freq, pitch_error, volume, stability = feature_queue.get()

        features = np.array(
            [[pitch_error, volume, stability, detected_freq, expected_freq]],
            dtype=np.float32,
        )

        feedback = str(model.predict(features)[0])

        if detected_freq <= 0 or volume < MIN_VOLUME:
            feedback = "silent"
        elif stability > MAX_STABILITY:
            feedback = "unstable"

        confidence = get_model_confidence(model, features)

        feedback_client.send_message(
            "/violin/feedback",
            [feedback, confidence, pitch_error],
        )

        print(
            f"note={note_index} | feedback={feedback} | "
            f"confidence={confidence:.2f} | error={pitch_error:.1f} cents"
        )


def main():
    server_thread = threading.Thread(target=start_feature_server, daemon=True)
    server_thread.start()
    classify_loop()


if __name__ == "__main__":
    main()
