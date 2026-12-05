import argparse
import json
import os
import sqlite3
import threading
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import dotenv_values
from flask import Flask, jsonify, request, send_file

from .providers import GenerationError, MODELS, estimated_micros, normalize_audio, openrouter_usage, reserve_micros, synthesize
from .store import CAP, Store, atomic_write


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs/hebrew-real-synthetic-pairing/Hebrew_Pairing_Manifest.csv"
OPENAI_MANIFEST = Path(__file__).with_name("openai_pairing_manifest.csv")
DATA = ROOT / "synthetic_dataset"
ENV = ROOT / ".env"
KEYS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_REALTIME_MINI_AUDIO_USD_PER_MILLION")


def settings():
    config = dotenv_values(ENV)
    return {key: (os.environ.get(key) or config.get(key) or "").strip() for key in KEYS}


def realtime_rate(config):
    try:
        rate = Decimal(config[KEYS[-1]])
        return rate if rate.is_finite() and 0 < rate <= 1000 else None
    except InvalidOperation:
        return None


def blocked(model, config):
    spec = MODELS[model]
    if not config[spec.key_name]:
        return "Missing " + spec.key_name
    if spec.route == "OpenAI Realtime" and realtime_rate(config) is None:
        return "Enter the verified legacy audio token rate in .env."
    return ""


class Dashboard:
    def __init__(self, folder, manifest, generator=synthesize, config=settings):
        self.store = Store(folder, manifest)
        self.generator = generator
        self.config = config
        self.lock = threading.Lock()
        self.export_lock = threading.Lock()
        self.stop = threading.Event()
        self.running = None
        self.message = ""
        self.export_error = ""
        self.export()

    def export(self):
        with self.export_lock:
            try:
                self.store.export()
                self.export_error = ""
            except OSError:
                self.export_error = "CSV refresh failed. Close the exported CSV in Excel and try Refresh CSV."

    def start(self, model, limit, pair=None):
        config = self.config()
        if reason := blocked(model, config):
            raise ValueError(reason)
        with self.lock:
            if self.running:
                raise ValueError("A job is already active. Stop it or wait for it to finish.")
            queue = self.store.select(model=model, pair=pair, pending=not pair, limit=limit)
            if not queue:
                raise ValueError("There are no pending rows for this model.")
            if pair and queue[0]["status"] not in {"failed", "rejected"}:
                raise ValueError("Only failed or rejected clips can be retried.")
            self.stop.clear()
            self.running = model
            self.message = ""
            threading.Thread(target=self.run, args=(queue, config, bool(pair)), daemon=True).start()

    def run(self, queue, config, retry):
        try:
            for record in queue:
                if self.stop.is_set():
                    self.message = "Paused after the last in-flight request."
                    return
                row = json.loads(record["payload"])
                model = row["planned_model"]
                rate = realtime_rate(config) or Decimal(0)
                amount = reserve_micros(row, rate)
                attempt = self.store.reserve(record["id"], amount, len(row["transcript_he"]), retry=retry)
                result = self.generate(row, attempt, config, rate)
                reason = self.store.finish(attempt, result, rate_based=model == "openai/tts-1")
                self.export()
                if reason:
                    self.message = reason
                    return
            self.message = "Batch finished."
        except (ValueError, sqlite3.IntegrityError) as error:
            self.message = str(error)
        except Exception as error:
            self.message = f"Job interrupted ({type(error).__name__}). Check the ledger before retrying."
        finally:
            with self.lock:
                self.running = None

    def generate(self, row, attempt, config, rate):
        model = row["planned_model"]
        folder = self.store.folder / model / row["split"] / row["pair_id"] / f"take-{attempt:06d}"
        spec = MODELS[model]
        result = {}
        technical = {}
        try:
            folder.mkdir(parents=True, exist_ok=False)
            raw = folder / ("source." + spec.format)
            result = self.generator(row, config[spec.key_name], rate, raw)
            if not result.get("error"):
                served = result.get("served_model")
                expected = model if spec.route == "OpenRouter" else model.split("/", 1)[1]
                if served and not (served == expected or (served.startswith(expected + "-")
                        and served[len(expected) + 1:][:1].isdigit())):
                    raise GenerationError("The provider returned a different model. The take needs investigation.")
                audio = folder / "audio.wav"
                technical = normalize_audio(raw, audio)
                result.update(estimate=estimated_micros(row, technical["duration_s"], rate),
                              duration=technical["duration_s"], pcm_sha256=technical["pcm_sha256"],
                              audio=audio.relative_to(self.store.folder).as_posix())
                if model == "openai/tts-1":
                    result["billing_basis"] = "character_rate"
        except GenerationError as error:
            result["error"] = str(error)
        except Exception as error:
            result["error"] = f"Generation or file write failed ({type(error).__name__}). Billing may still apply."
        if folder.is_dir():
            metadata = {
                "pair_id": row["pair_id"], "real_clip_id": row["real_clip_id"], "split": row["split"],
                "real_audio_path": row.get("real_audio_path", ""), "transcript_he": row["transcript_he"],
                "model": model, "route": spec.route, "voice": row["proposed_voice_selector"],
                "attempt_id": attempt, "technical": technical, "provider": result,
            }
            try:
                atomic_write(folder / "metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
            except OSError:
                result["error"] = "Audio metadata could not be saved. The take was not marked ready."
        return result

    def reconcile(self):
        key = self.config()["OPENROUTER_API_KEY"]
        if not key:
            raise ValueError("Missing OPENROUTER_API_KEY.")
        with self.lock:
            if self.running:
                raise ValueError("Wait for the current job before refreshing billing.")
            self.running = "billing"

        def refresh():
            try:
                count = self.store.reconcile(lambda request_id: openrouter_usage(key, request_id, timeout=4))
                self.export()
                self.message = f"OpenRouter updated {count} billing records."
            except Exception as error:
                self.message = f"Billing refresh failed ({type(error).__name__})."
            finally:
                with self.lock:
                    self.running = None
        threading.Thread(target=refresh, daemon=True).start()


def create_app(dashboard):
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 8192

    @app.before_request
    def loopback_only():
        if request.host.split(":")[0].lower() not in {"localhost", "127.0.0.1"}:
            return jsonify(error="Open the dashboard on localhost."), 400
        if request.method == "POST":
            origin = request.headers.get("Origin")
            if not request.is_json or (origin and origin != f"http://{request.host}"):
                return jsonify(error="This action requires a local JSON request."), 403

    @app.after_request
    def local_headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; object-src 'none'"
        return response

    @app.errorhandler(ValueError)
    def bad_input(error):
        return jsonify(error=str(error)), 400

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        config = dashboard.config()
        data = dashboard.store.status()
        totals, costs = Counter(), Counter()
        for slug, item in data.items():
            totals.update(item["counts"])
            costs.update(item["cost"])
            spec = MODELS[slug]
            item.update(label=spec.label, route=spec.route, sunset=spec.sunset, blocked=blocked(slug, config))
        return jsonify(models=data, totals=totals, costs=costs, cap=CAP, active=dashboard.running,
                       produced=sum(item.get("produced", 0) for item in data.values()),
                       message=dashboard.message, export_error=dashboard.export_error,
                       keys={key: bool(config[key]) for key in KEYS[:2]})

    @app.post("/api/start")
    def start():
        data = request.get_json()
        if not isinstance(data, dict):
            raise ValueError("Invalid batch.")
        model, count, pair = data.get("model"), data.get("count"), data.get("pair")
        if not isinstance(model, str) or model not in MODELS or (pair is not None and not isinstance(pair, str)):
            raise ValueError("Select an approved model.")
        if type(count) is not int or not 1 <= count <= 1063:
            raise ValueError("Batch size must be between 1 and 1063.")
        dashboard.start(model, count, pair)
        return jsonify(ok=True), 202

    @app.post("/api/stop")
    def stop():
        dashboard.stop.set()
        return jsonify(ok=True)

    @app.post("/api/reconcile")
    def reconcile():
        dashboard.reconcile()
        return jsonify(ok=True), 202

    @app.post("/api/export")
    def export():
        dashboard.export()
        return jsonify(message=dashboard.export_error or "CSV files refreshed.")

    @app.get("/api/clips")
    def clips():
        model = request.args.get("model")
        if model not in MODELS:
            raise ValueError("Select an approved model.")
        output = []
        for record in dashboard.store.select(model=model):
            row = json.loads(record["payload"])
            output.append({key: record[key] for key in ("id", "split", "status", "error", "duration", "attempt", "attempt_count")}
                          | {"voice": row["proposed_voice"], "text": row["transcript_he"],
                             "has_audio": bool(record["audio"]), "has_real_audio": bool(row.get("real_audio_path"))})
        return jsonify(output)

    @app.post("/api/clips/<pair>/review")
    def review(pair):
        data = request.get_json()
        decision = data.get("decision") if isinstance(data, dict) else None
        if decision not in ("accepted", "rejected"):
            raise ValueError("Choose accepted or rejected.")
        dashboard.store.review(pair, decision)
        dashboard.export()
        return jsonify(ok=True)

    @app.get("/api/clips/<pair>/<kind>.wav")
    def audio(pair, kind):
        matches = dashboard.store.select(pair=pair)
        if not matches or kind not in {"synthetic", "real"}:
            return jsonify(error="Recording not found."), 404
        row = matches[0]
        if kind == "real":
            folder = ROOT / "hebrew-real-recordings-pilot"
            path = ROOT / json.loads(row["payload"]).get("real_audio_path", "")
        else:
            folder = dashboard.store.folder
            path = folder / row["audio"] if row["audio"] else folder
        resolved = path.resolve()
        if not resolved.is_relative_to(folder.resolve()) or not resolved.is_file():
            return jsonify(error="Recording not found."), 404
        return send_file(resolved, mimetype="audio/wav", conditional=True)

    @app.get("/api/export/<name>")
    def download(name):
        if name not in {"manifest.csv", "billing.csv"}:
            return jsonify(error="Export not found."), 404
        return send_file(dashboard.store.folder / name, as_attachment=True, download_name=name)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--manifest", type=Path, default=MANIFEST if MANIFEST.is_file() else OPENAI_MANIFEST,
                        help="Pairing CSV. Defaults to the local full pilot or the included OpenAI queue.")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="Dataset and billing ledger directory.")
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error("Supply the local pairing CSV with --manifest.")
    directory = args.data_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # One server owns the ledger. The OS releases this lock on exit or crash.
    lockfile = directory / ".dashboard.lock"
    with lockfile.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        create_app(Dashboard(directory, args.manifest)).run(host="127.0.0.1", port=args.port, debug=False,
                                                 use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
