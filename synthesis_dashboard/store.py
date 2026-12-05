import csv
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone

from .providers import MODELS


CAP = 10_000_000
VIEW = """SELECT p.*, a.id AS attempt, a.status AS attempt_status, a.audio, a.error, a.duration,
                 a.pcm_sha256, a.served_model, a.request_id,
                 (SELECT COUNT(*) FROM attempts WHERE pair_id=p.id) AS attempt_count
          FROM pairs p LEFT JOIN attempts a ON a.id=(SELECT MAX(id) FROM attempts WHERE pair_id=p.id)"""


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


class Store:
    def __init__(self, folder, manifest):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "dataset.sqlite3"
        raw = manifest.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pairs (
                    id TEXT PRIMARY KEY, model TEXT NOT NULL, split TEXT NOT NULL, payload TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', reviewed_at TEXT, approval_basis TEXT
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, pair_id TEXT NOT NULL REFERENCES pairs(id),
                    status TEXT NOT NULL, reserved INTEGER NOT NULL, accounted INTEGER NOT NULL,
                    reported INTEGER, measured INTEGER, estimate INTEGER, billing_basis TEXT,
                    request_id TEXT, served_model TEXT, input_tokens INTEGER, output_tokens INTEGER,
                    audio_tokens INTEGER, chars INTEGER NOT NULL, audio TEXT, duration REAL,
                    pcm_sha256 TEXT, error TEXT, started_at TEXT NOT NULL, finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS attempt_pair ON attempts(pair_id, id);
                CREATE UNIQUE INDEX IF NOT EXISTS one_running_request ON attempts(status) WHERE status='running';
            """)
            with db:
                if "approval_basis" not in {r["name"] for r in db.execute("PRAGMA table_info(pairs)")}:
                    db.execute("ALTER TABLE pairs ADD COLUMN approval_basis TEXT")
                    db.execute("""UPDATE pairs SET approval_basis='individual_review'
                                  WHERE status IN ('accepted','rejected')""")
                old = db.execute("SELECT value FROM config WHERE key='manifest_sha256'").fetchone()
                if old is not None and old["value"] != fingerprint:
                    raise RuntimeError("The pairing manifest changed. Use a separate dataset directory or restore the original.")
                if old is None:
                    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
                    if not rows or not {r["planned_model"] for r in rows} <= MODELS.keys():
                        raise ValueError("The pairing manifest must contain rows for approved model IDs.")
                    for row in rows:
                        model, pair = row["planned_model"], row["pair_id"]
                        if (not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", pair)
                                or row["split"] not in {"train", "validation", "test"}
                                or row["planned_route"] != MODELS[model].route or not row["transcript_he"].strip()
                                or not row["proposed_voice_selector"].strip()):
                            raise ValueError(f"Invalid generation assignment for {pair!r}.")
                        db.execute("INSERT INTO pairs(id, model, split, payload) VALUES(?,?,?,?)",
                                   (pair, model, row["split"], json.dumps(row, ensure_ascii=False)))
                    db.execute("INSERT INTO config VALUES('manifest_sha256',?)", (fingerprint,))
                db.execute("""UPDATE pairs SET status='failed' WHERE status='running'""")
                db.execute("""UPDATE attempts SET status='interrupted', error=?, finished_at=? WHERE status='running'""",
                           ("Interrupted before billing was settled. Reservation retained.", stamp()))
        atomic_write(folder / "pairing_input.csv", raw)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
        finally:
            db.close()

    def reserve(self, pair, amount, chars, retry=False):
        with self.connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM pairs WHERE id=?", (pair,)).fetchone()
            count = db.execute("SELECT COUNT(*) FROM attempts WHERE pair_id=?", (pair,)).fetchone()[0]
            allowed = {"failed", "rejected"} if retry else {"pending"}
            if row["status"] not in allowed or count >= 2:
                raise ValueError("This pair cannot be generated again.")
            accounted = db.execute("SELECT COALESCE(SUM(accounted),0) FROM attempts").fetchone()[0]
            if accounted + amount > CAP:
                raise ValueError("The next reservation would exceed the $10 budget.")
            result = db.execute("""INSERT INTO attempts(pair_id,status,reserved,accounted,chars,started_at)
                                 VALUES(?,'running',?,?,?,?)""", (pair, amount, amount, chars, stamp()))
            db.execute("UPDATE pairs SET status='running', reviewed_at=NULL, approval_basis=NULL WHERE id=?", (pair,))
            return result.lastrowid

    def finish(self, attempt, result, rate_based=False):
        with self.connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT pair_id,reserved FROM attempts WHERE id=?", (attempt,)).fetchone()
            accounted = next((result[k] for k in ("reported", "measured") if result.get(k) is not None), None)
            if accounted is None and rate_based and not result.get("error"):
                accounted = result.get("estimate")
            if accounted is None:
                accounted = max(prior["reserved"], result.get("estimate") or 0)
            error = result.get("error")
            if result.get("pcm_sha256") and db.execute(
                "SELECT 1 FROM attempts WHERE pcm_sha256=? AND status='generated'", (result["pcm_sha256"],)
            ).fetchone():
                error = "The PCM hash duplicates another generated recording."
            status = "failed" if error else "generated"
            fields = ("reported", "measured", "estimate", "billing_basis", "request_id", "served_model",
                      "input_tokens", "output_tokens", "audio_tokens", "audio", "duration", "pcm_sha256")
            db.execute(f"""UPDATE attempts SET status=?, accounted=?, error=?, finished_at=?,
                        {','.join(key + '=?' for key in fields)} WHERE id=?""",
                       (status, accounted, error, stamp(), *(result.get(key) for key in fields), attempt))
            db.execute("UPDATE pairs SET status=? WHERE id=?",
                       ("review" if status == "generated" else "failed", prior["pair_id"]))
            return error or ("Provider charge exceeded its reservation. Check billing before continuing."
                             if accounted > prior["reserved"] else None)

    def review(self, pair, decision):
        with self.connection() as db, db:
            result = db.execute("""UPDATE pairs SET status=?, reviewed_at=?, approval_basis='individual_review'
                                   WHERE id=? AND status='review'""",
                                (decision, stamp(), pair))
            if result.rowcount != 1:
                raise ValueError("This recording is not waiting for review.")

    def approve_batch(self, pairs):
        with self.connection() as db, db:
            for pair in pairs:
                result = db.execute("""UPDATE pairs SET status='accepted', reviewed_at=?, approval_basis='user_bulk'
                                       WHERE id=? AND status='review'""", (stamp(), pair))
                if result.rowcount != 1:
                    raise ValueError(f"Pair {pair} is no longer waiting for review.")

    def select(self, model=None, pair=None, pending=False, limit=None):
        where, params = [], []
        for column, value in (("p.model", model), ("p.id", pair), ("p.status", "pending" if pending else None)):
            if value is not None:
                where.append(column + "=?")
                params.append(value)
        query = VIEW + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY p.rowid"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self.connection() as db:
            return [dict(row) for row in db.execute(query, params)]

    def status(self):
        with self.connection() as db:
            counts = db.execute("SELECT model,split,status,COUNT(*) AS total FROM pairs GROUP BY model,split,status").fetchall()
            produced = db.execute("""SELECT p.model,p.split,COUNT(DISTINCT p.id) clips,COUNT(*) takes
                               FROM pairs p JOIN attempts a ON p.id=a.pair_id
                               WHERE a.status='generated' GROUP BY p.model,p.split""").fetchall()
            costs = db.execute("""SELECT p.model,SUM(a.accounted) accounted,SUM(a.reported) reported,
                         SUM(a.measured) measured,
                         SUM(CASE WHEN a.reported IS NULL AND a.measured IS NULL THEN a.estimate ELSE 0 END) estimate,
                         SUM(CASE WHEN a.reported IS NULL AND a.measured IS NULL
                                  AND COALESCE(a.billing_basis,'')!='character_rate' THEN a.accounted ELSE 0 END) held,
                         SUM(COALESCE(a.input_tokens,0)) input_tokens,SUM(COALESCE(a.output_tokens,0)) output_tokens,
                         SUM(CASE WHEN p.model LIKE 'elevenlabs/%' OR p.model='openai/tts-1' THEN a.chars ELSE 0 END) billed_chars,
                         COUNT(*) attempts FROM attempts a JOIN pairs p ON p.id=a.pair_id GROUP BY p.model""").fetchall()
        active_models = {row["model"] for row in counts}
        records = {key: {"counts": Counter(), "splits": {}, "cost": {}} for key in MODELS if key in active_models}
        for row in counts:
            model = records[row["model"]]
            model["counts"][row["status"]] += row["total"]
            model["splits"].setdefault(row["split"], Counter())[row["status"]] += row["total"]
        for row in produced:
            model = records[row["model"]]
            model["produced"] = model.get("produced", 0) + row["clips"]
            model["takes"] = model.get("takes", 0) + row["takes"]
            model.setdefault("split_produced", {})[row["split"]] = row["clips"]
        for row in costs:
            records[row["model"]]["cost"] = {key: row[key] or 0 for key in row.keys() if key != "model"}
        return records

    def reconcile(self, lookup):
        with self.connection() as db:
            pending = db.execute("""SELECT a.id,a.request_id FROM attempts a JOIN pairs p ON p.id=a.pair_id
                                  WHERE p.model NOT LIKE 'openai/%' AND reported IS NULL AND request_id IS NOT NULL
                                  ORDER BY a.id LIMIT 12""").fetchall()
        matched = 0
        for row in pending:
            billing = lookup(row["request_id"])
            if billing.get("reported") is None:
                continue
            with self.connection() as db, db:
                db.execute("""UPDATE attempts SET reported=?, accounted=?, billing_basis=?, input_tokens=?,
                           output_tokens=?, served_model=COALESCE(?,served_model) WHERE id=?""",
                           (billing["reported"], billing["reported"], billing["billing_basis"], billing.get("input_tokens"),
                            billing.get("output_tokens"), billing.get("served_model"), row["id"]))
            matched += 1
        return matched

    def export(self):
        rows = []
        for record in self.select():
            row = json.loads(record["payload"])
            generated = record["attempt_status"] == "generated"
            row.update(status=record["status"], synthetic_clip_id=record["id"] if generated else "",
                       synthetic_audio_path=record["audio"] if generated else "",
                       synthetic_duration_s=record["duration"] if generated else "",
                       served_model=record["served_model"] or "", synthetic_pcm_sha256=record["pcm_sha256"] if generated else "",
                       synthetic_transcript_qc={"accepted": "human_accepted", "rejected": "human_rejected"}.get(
                           record["status"], "pending" if generated else "")
                       if record["approval_basis"] != "user_bulk" else "not_verified_by_listening",
                       synthetic_attempt_id=record["attempt"] or "", reviewed_at=record["reviewed_at"] or "",
                       approval_basis=record["approval_basis"] or "")
            rows.append(row)
        self.write_csv("manifest.csv", rows, list(rows[0]))
        with self.connection() as db:
            cursor = db.execute("""SELECT a.*,p.model,p.split FROM attempts a JOIN pairs p ON p.id=a.pair_id ORDER BY a.id""")
            attempts = [dict(row) for row in cursor]
            columns = [column[0] for column in cursor.description]
        for row in attempts:
            row["accounted_usd"] = f'{row["accounted"]/1_000_000:.6f}'
            row["reported_usd"] = "" if row["reported"] is None else f'{row["reported"]/1_000_000:.6f}'
        self.write_csv("billing.csv", attempts, [*columns, "accounted_usd", "reported_usd"])

    def write_csv(self, filename, rows, columns):
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(self.folder / filename, output.getvalue().encode("utf-8-sig"))
