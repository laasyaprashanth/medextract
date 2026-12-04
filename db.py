"""SQLite storage for patients, notes, extracted entities, alerts and the audit log."""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE, "storage", "medextract.db"))
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mrn TEXT UNIQUE, name TEXT, age INTEGER, sex TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER REFERENCES patients(id) ON DELETE CASCADE,
    title TEXT, note_type TEXT, source TEXT, text TEXT, result TEXT,
    n_entities INTEGER, n_alerts INTEGER, processing_ms REAL, pipeline_version TEXT,
    deidentified INTEGER DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER REFERENCES notes(id) ON DELETE CASCADE, patient_id INTEGER,
    type TEXT, text TEXT, concept_name TEXT, icd10 TEXT, snomed TEXT, rxnorm TEXT,
    assertion TEXT, experiencer TEXT, temporality TEXT, section TEXT, source TEXT, confidence REAL,
    attributes TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER REFERENCES notes(id) ON DELETE CASCADE, patient_id INTEGER,
    type TEXT, severity TEXT, message TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, action TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS ix_ent_note ON entities(note_id);
CREATE INDEX IF NOT EXISTS ix_ent_concept ON entities(concept_name);
CREATE INDEX IF NOT EXISTS ix_ent_patient ON entities(patient_id);
CREATE INDEX IF NOT EXISTS ix_notes_patient ON notes(patient_id);
"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with _lock:
        c = sqlite3.connect(DB_PATH)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            yield c
            c.commit()
        finally:
            c.close()


def init():
    with conn() as c:
        c.executescript(SCHEMA)


def rows(cur):
    return [dict(r) for r in cur.fetchall()]


def audit(action, detail=""):
    with conn() as c:
        c.execute("INSERT INTO audit_log (ts, action, detail) VALUES (?,?,?)", (now(), action, str(detail)[:500]))


# ---------------------------------------------------------------- patients
def create_patient(name=None, age=None, sex=None, mrn=None):
    with conn() as c:
        if mrn:
            r = c.execute("SELECT id FROM patients WHERE mrn=?", (mrn,)).fetchone()
            if r:
                return r["id"]
        cur = c.execute("INSERT INTO patients (mrn, name, age, sex, created_at) VALUES (?,?,?,?,?)",
                        (mrn, name, age, sex, now()))
        pid = cur.lastrowid
        if not mrn:
            c.execute("UPDATE patients SET mrn=? WHERE id=?", (f"MX{100000 + pid}", pid))
        return pid


def list_patients():
    with conn() as c:
        return rows(c.execute("""
            SELECT p.*, COUNT(DISTINCT n.id) AS notes, MAX(n.created_at) AS last_note,
                   (SELECT COUNT(*) FROM alerts a WHERE a.patient_id = p.id AND a.severity='high') AS high_alerts
            FROM patients p LEFT JOIN notes n ON n.patient_id = p.id
            GROUP BY p.id ORDER BY COALESCE(MAX(n.created_at), p.created_at) DESC"""))


def get_patient(pid):
    with conn() as c:
        r = c.execute("SELECT * FROM patients WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None


def delete_patient(pid):
    with conn() as c:
        c.execute("DELETE FROM entities WHERE patient_id=?", (pid,))
        c.execute("DELETE FROM alerts WHERE patient_id=?", (pid,))
        c.execute("DELETE FROM notes WHERE patient_id=?", (pid,))
        c.execute("DELETE FROM patients WHERE id=?", (pid,))


# ---------------------------------------------------------------- notes
def save_note(patient_id, title, note_type, source, text, result, deidentified=False):
    ts = now()
    with conn() as c:
        cur = c.execute("""INSERT INTO notes (patient_id, title, note_type, source, text, result, n_entities, n_alerts,
                           processing_ms, pipeline_version, deidentified, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (patient_id, title, note_type, source, text, json.dumps(result), result["stats"]["entities"],
                         len(result["alerts"]), result["stats"].get("processing_ms"), result["pipeline"]["version"],
                         int(deidentified), ts))
        nid = cur.lastrowid
        for e in result["entities"]:
            cpt = e.get("concept") or {}
            attrs = dict(e.get("attributes") or {})
            if e.get("reactions"):
                attrs["reactions"] = e["reactions"]
            if e.get("role"):
                attrs["role"] = e["role"]
            c.execute("""INSERT INTO entities (note_id, patient_id, type, text, concept_name, icd10, snomed, rxnorm, assertion,
                         experiencer, temporality, section, source, confidence, attributes, created_at)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (nid, patient_id, e["type"], e["text"], cpt.get("name") or e["text"], cpt.get("icd10"), cpt.get("snomed"),
                       cpt.get("rxnorm"), e["assertion"], e["experiencer"], e["temporality"], e["section"], e["source"],
                       e["confidence"], json.dumps(attrs), ts))
        for a in result["alerts"]:
            c.execute("INSERT INTO alerts (note_id, patient_id, type, severity, message, created_at) VALUES (?,?,?,?,?,?)",
                      (nid, patient_id, a["type"], a["severity"], a["message"], ts))
        return nid


def list_notes(patient_id=None, limit=200):
    q = """SELECT n.id, n.patient_id, n.title, n.note_type, n.source, n.n_entities, n.n_alerts, n.processing_ms,
                  n.created_at, n.deidentified, p.name AS patient_name, p.mrn
           FROM notes n LEFT JOIN patients p ON p.id = n.patient_id"""
    args = []
    if patient_id:
        q += " WHERE n.patient_id=?"
        args.append(patient_id)
    q += " ORDER BY n.id DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        return rows(c.execute(q, args))


def get_note(nid):
    with conn() as c:
        r = c.execute("SELECT n.*, p.name AS patient_name, p.mrn FROM notes n LEFT JOIN patients p ON p.id=n.patient_id WHERE n.id=?", (nid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["result"] = json.loads(d["result"])
        return d


def delete_note(nid):
    with conn() as c:
        c.execute("DELETE FROM entities WHERE note_id=?", (nid,))
        c.execute("DELETE FROM alerts WHERE note_id=?", (nid,))
        c.execute("DELETE FROM notes WHERE id=?", (nid,))


def count_notes():
    with conn() as c:
        return c.execute("SELECT COUNT(*) FROM notes").fetchone()[0]


# ---------------------------------------------------------------- analytics / search
def analytics():
    with conn() as c:
        one = lambda q, *a: c.execute(q, a).fetchone()[0]
        top = lambda t, n=10: rows(c.execute(
            """SELECT concept_name AS name, COALESCE(icd10, rxnorm) AS code, COUNT(*) AS mentions,
                      COUNT(DISTINCT patient_id) AS patients
               FROM entities WHERE type=? AND assertion!='negated' AND experiencer='patient'
               GROUP BY concept_name ORDER BY patients DESC, mentions DESC LIMIT ?""", (t, n)))
        return {
            "totals": {
                "patients": one("SELECT COUNT(*) FROM patients"),
                "notes": one("SELECT COUNT(*) FROM notes"),
                "entities": one("SELECT COUNT(*) FROM entities"),
                "alerts": one("SELECT COUNT(*) FROM alerts"),
                "high_alerts": one("SELECT COUNT(*) FROM alerts WHERE severity='high'"),
                "avg_processing_ms": round(one("SELECT COALESCE(AVG(processing_ms),0) FROM notes"), 1),
                "coded_share": round(one("SELECT CAST(SUM(CASE WHEN icd10 IS NOT NULL OR rxnorm IS NOT NULL OR snomed IS NOT NULL THEN 1 ELSE 0 END) AS REAL)/MAX(COUNT(*),1) FROM entities"), 3),
            },
            "by_type": rows(c.execute("SELECT type, COUNT(*) AS n FROM entities GROUP BY type ORDER BY n DESC")),
            "by_assertion": rows(c.execute("SELECT assertion, COUNT(*) AS n FROM entities GROUP BY assertion")),
            "by_source": rows(c.execute("SELECT source, COUNT(*) AS n FROM entities GROUP BY source ORDER BY n DESC")),
            "alerts_by_type": rows(c.execute("SELECT type, severity, COUNT(*) AS n FROM alerts GROUP BY type, severity ORDER BY n DESC")),
            "top_diseases": top("DISEASE"), "top_symptoms": top("SYMPTOM"), "top_medications": top("MEDICATION"),
            "top_allergies": top("ALLERGY"), "top_treatments": top("TREATMENT"),
            "notes_per_day": rows(c.execute("SELECT substr(created_at,1,10) AS day, COUNT(*) AS n FROM notes GROUP BY day ORDER BY day DESC LIMIT 30")),
            "recent_alerts": rows(c.execute("""SELECT a.*, p.name AS patient_name, p.mrn FROM alerts a LEFT JOIN patients p ON p.id=a.patient_id
                                               ORDER BY CASE a.severity WHEN 'high' THEN 0 ELSE 1 END, a.id DESC LIMIT 15""")),
        }


def search(q, type_=None, limit=100):
    like = f"%{q.lower()}%"
    sql = """SELECT e.note_id, e.patient_id, e.type, e.text, e.concept_name, e.icd10, e.rxnorm, e.assertion, e.experiencer,
                    n.title, n.created_at, p.name AS patient_name, p.mrn
             FROM entities e JOIN notes n ON n.id=e.note_id LEFT JOIN patients p ON p.id=e.patient_id
             WHERE (lower(e.concept_name) LIKE ? OR lower(e.text) LIKE ? OR lower(COALESCE(e.icd10,'')) LIKE ? OR COALESCE(e.rxnorm,'') = ?)"""
    args = [like, like, like, q]
    if type_:
        sql += " AND e.type=?"
        args.append(type_)
    sql += " ORDER BY n.id DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        return rows(c.execute(sql, args))


def patient_entities(pid):
    with conn() as c:
        return rows(c.execute("""SELECT e.*, n.created_at AS note_date, n.title AS note_title FROM entities e
                                 JOIN notes n ON n.id=e.note_id WHERE e.patient_id=? ORDER BY e.note_id""", (pid,)))


def patient_alerts(pid):
    with conn() as c:
        return rows(c.execute("SELECT * FROM alerts WHERE patient_id=? ORDER BY CASE severity WHEN 'high' THEN 0 ELSE 1 END, id DESC", (pid,)))


def audit_log(limit=100):
    with conn() as c:
        return rows(c.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)))
