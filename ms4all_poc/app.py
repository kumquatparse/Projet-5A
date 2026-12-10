"""Local report studio. Run: python app.py --port 8765"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import secrets
import threading
import time
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from core import build_report, validate_dataset
from llm import assist_report, public_configuration
from pdf_report import render_pdf

ROOT = Path(__file__).resolve().parent
MAX_BODY = 2_000_000
_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()
_ttl = 15 * 60


def request_fingerprint(data: dict, options: dict) -> str:
    raw = json.dumps({"data": data, "options": options}, ensure_ascii=False,
                     sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def create_preview(data: dict, options: dict) -> dict:
    dataset = validate_dataset(data)
    report = assist_report(build_report(dataset, options), bool(options.get("use_llm", False)))
    token = secrets.token_urlsafe(24)
    report["preview_token"] = token
    with _cache_lock:
        now = time.monotonic()
        for old in list(_cache):
            if now - _cache[old][0] > _ttl:
                del _cache[old]
        _cache[token] = (now, request_fingerprint(data, options), copy.deepcopy(report))
        while len(_cache) > 32:
            _cache.popitem(last=False)
    return report


def report_for_export(data: dict, options: dict, token: str | None = None) -> dict:
    if token:
        with _cache_lock:
            saved = _cache.get(token)
        if not saved or time.monotonic() - saved[0] > _ttl:
            raise ValueError("L'aperçu a expiré. Générez un nouvel aperçu avant l'export.")
        if not secrets.compare_digest(saved[1], request_fingerprint(data, options)):
            raise ValueError("Les paramètres ont changé. Actualisez l'aperçu avant l'export.")
        return copy.deepcopy(saved[2])
    return create_preview(data, options)


class Handler(BaseHTTPRequestHandler):
    server_version = "MS4ALL-POC/1.0"

    def setup(self):
        super().setup()
        self.connection.settimeout(35)

    def _local_request(self) -> bool:
        allowed = {"127.0.0.1", "localhost"}
        try:
            host = urllib.parse.urlsplit("http://" + self.headers.get("Host", "")).hostname
            if host not in allowed:
                return False
            origin = self.headers.get("Origin")
            if origin:
                parsed = urllib.parse.urlsplit(origin)
                if (parsed.scheme != "http" or parsed.hostname not in allowed
                        or parsed.port != self.server.server_port):
                    return False
            return True
        except ValueError:
            return False

    def _send(self, status: int, content: bytes, content_type: str, download: bool = False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="rapport_ms4all.pdf"')
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status: int, content: dict):
        self._send(status, json.dumps(content, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        if not self._local_request():
            self._json(403, {"error": "Accès local uniquement."})
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/config":
            self._json(200, public_configuration())
        elif path == "/api/examples":
            examples = []
            for file in sorted((ROOT / "data").glob("demo_*.json")):
                data = json.loads(file.read_text(encoding="utf-8"))
                examples.append({k: data[k] for k in ("id", "title", "molecule", "process", "demo")})
            self._json(200, {"examples": examples})
        elif path.startswith("/api/examples/"):
            identifier = urllib.parse.unquote(path.rsplit("/", 1)[-1])
            for file in (ROOT / "data").glob("demo_*.json"):
                data = json.loads(file.read_text(encoding="utf-8"))
                if data["id"] == identifier:
                    self._json(200, data)
                    return
            self._json(404, {"error": "Exemple introuvable."})
        elif path in {"/", "/index.html", "/app.js", "/styles.css"}:
            name = "index.html" if path == "/" else path[1:]
            mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
            file = ROOT / "static" / name
            if file.is_file():
                self._send(200, file.read_bytes(), mime[file.suffix] + "; charset=utf-8")
            else:
                self._json(503, {"error": "Interface en cours de préparation."})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._json(404, {"error": "Ressource introuvable."})

    def do_POST(self):
        if not self._local_request():
            # Consume a bounded body so closing the Windows socket does not
            # reset the connection before the JSON error can reach the client.
            try:
                rejected_length = int(self.headers.get("Content-Length", "0"))
                if 0 < rejected_length <= MAX_BODY:
                    self.rfile.read(rejected_length)
            except (ValueError, OSError):
                pass
            self._json(403, {"error": "Accès local uniquement."})
            return
        path = urllib.parse.urlsplit(self.path).path
        if path not in {"/api/preview", "/api/pdf"}:
            self._json(404, {"error": "Ressource introuvable."})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Le contenu doit être du JSON.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Fichier vide ou trop volumineux (maximum 2 Mo).")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                raise ValueError("Un objet data contenant les résultats est requis.")
            options = payload.get("options", {})
            if not isinstance(options, dict):
                raise ValueError("Les options doivent être un objet JSON.")
            if "use_llm" in options and not isinstance(options["use_llm"], bool):
                raise ValueError("L'option IA doit être un booléen.")
            if path == "/api/preview":
                self._json(200, create_preview(payload["data"], options))
            else:
                token = payload.get("preview_token")
                if token is not None and not isinstance(token, str):
                    raise ValueError("Jeton d'aperçu invalide.")
                report = report_for_export(payload["data"], options, token)
                self._send(200, render_pdf(report), "application/pdf", download=True)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            message = str(error) if isinstance(error, ValueError) else "Données ou paramètres invalides."
            self._json(400, {"error": message})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self._json(500, {"error": "La génération a échoué. Vérifiez le format des données."})


def main():
    parser = argparse.ArgumentParser(description="MS4ALL Report Studio - prototype local")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Ouvrir le navigateur")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"MS4ALL Report Studio : {address}", flush=True)
    print("Arrêt : Ctrl+C. Les données restent en mémoire, sauf appel IA explicitement activé.", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
