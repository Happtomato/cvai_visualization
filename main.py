"""Run the local drawing lab from PyCharm or with python main.py."""
import json
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Timer

from gan import MAX_ROUNDS, UPDATES_PER_ROUND, train_dialogue
from image_import import public_image
from models import GRID_SIZES, KERNELS, MAX_STEPS, SIZE, STEPS, encode, generate
from recognition import SketchClassifier

ROOT = Path(__file__).resolve().parent
CLASSIFIER = SketchClassifier()


class LabHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/api/image":
            self.import_image()
            return
        if self.path not in ("/api/encode", "/api/generate", "/api/gan"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 6 * max(GRID_SIZES)**2 + 512:
                raise ValueError("Ungültige Anfrage.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Ungültige Anfrage.")
            size = data.get("size", SIZE)
            if type(size) is not int or size not in GRID_SIZES:
                raise ValueError("Ungültige Rastergrösse.")
            pixels = data["pixels"]
            if (not isinstance(pixels, list) or len(pixels) != size*size
                    or any(type(value) is not int or not 0 <= value <= 255 for value in pixels)):
                raise ValueError("Die Pixelzahl passt nicht zur Rastergrösse.")
            filters, pooled, latent = encode(pixels, size)
            if self.path == "/api/encode":
                result = {
                    "filters": filters, "pool": pooled, "latent": latent,
                    "kernels": KERNELS, "size": size,
                }
                try:
                    result["recognition"] = CLASSIFIER.predict(pixels, latent, size)
                except NotImplementedError:
                    result["recognition"] = {"state": "exercise", "label": None, "scores": []}
            else:
                seed = data["seed"]
                if type(seed) is not int or not 0 <= seed < 2**32:
                    raise ValueError("Ungültiger Seed.")
                if not any(pixels):
                    raise ValueError("Zeichne zuerst eine Skizze.")
                if self.path == "/api/gan":
                    rounds = data.get("rounds", len(UPDATES_PER_ROUND))
                    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
                        raise ValueError("Ungültige Anzahl GAN-Runden.")
                    result = {"rounds": train_dialogue(pixels, latent, seed, size, rounds)}
                else:
                    steps = data.get("steps", STEPS)
                    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
                        raise ValueError("Ungültige Anzahl Diffusionsschritte.")
                    result = {"frames": generate(latent, seed, size, steps)}
        except NotImplementedError as error:
            self.send_payload(501, "application/json", json.dumps({"error": str(error)}).encode())
            return
        except (ValueError, KeyError, TypeError, UnicodeError):
            self.send_error(400, "Invalid drawing or seed")
            return

        self.send_payload(200, "application/json", json.dumps(result, separators=(",", ":")).encode())

    def import_image(self):
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Die Bildadresse ist zu lang.")
            data = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            self.send_error(400, "Invalid image address")
            return
        try:
            content_type, image = public_image(data.get("url") if isinstance(data, dict) else None)
        except ValueError as error:
            self.send_payload(400, "application/json", json.dumps({"error": str(error)}).encode())
            return
        self.send_payload(200, content_type, image)

    def send_payload(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    handler = partial(LabHandler, directory=str(ROOT / "static"))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Latent Lab läuft unter {url}", flush=True)
        Timer(0.3, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
