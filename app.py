"""MedExtract - Clinical NLP platform (FastAPI).

Run locally:  python app.py              -> http://127.0.0.1:8000   (API docs at /docs)
Production:   uvicorn app:app --host 0.0.0.0 --port $PORT
"""
import csv
import io
import json
import logging
import os
import time
from typing import List, Optional

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import db  # noqa: E402
from fhir import to_fhir  # noqa: E402
from nlp import online  # noqa: E402
from nlp.deid import deidentify  # noqa: E402
from nlp.knowledge import get_kb  # noqa: E402
from nlp.pipeline import PIPELINE_VERSION, get_pipeline  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("medextract")
API_KEY = os.environ.get("API_KEY")            # optional: protect the API with a key
MAX_CHARS = 60000
MAX_FILE_MB = 5

app = FastAPI(
    title="MedExtract Clinical NLP API",
    version="1.0.0",
    description="Extracts diseases, symptoms, medications, allergies and treatments from unstructured clinical notes, "
                "with negation/context detection, relation extraction, ICD-10-CM / SNOMED CT / RxNorm mapping, "
                "clinical safety alerts and FHIR R4 export.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.time()
    resp = await call_next(request)
    if request.url.path.startswith("/api"):
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, resp.status_code, (time.time() - t0) * 1000)
    return resp


def check_key(x_api_key: Optional[str] = Header(None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Invalid or missing X-API-Key header")


# ------------------------------------------------------------------ models
class ExtractIn(BaseModel):
    text: str = Field(..., description="Unstructured clinical note text")
    deidentify: bool = False
    live_terminology: bool = True


class PatientIn(BaseModel):
    name: Optional[str] = None
    age: Optional[int] = None
    sex: Optional[str] = None
    mrn: Optional[str] = None


class NoteIn(BaseModel):
    text: str
    title: Optional[str] = None
    note_type: Optional[str] = "Clinical note"
    patient_id: Optional[int] = None
    patient: Optional[PatientIn] = None
    deidentify: bool = False


# ------------------------------------------------------------------ helpers
def _process(text, deid=False, live=True):
    if not text or not text.strip():
        raise HTTPException(400, "Note text is empty")
    if len(text) > MAX_CHARS:
        raise HTTPException(413, f"Note is too long (max {MAX_CHARS} characters)")
    phi = []
    if deid:
        text, phi = deidentify(text)
    res = get_pipeline().process(text, use_online=live)
    res["deidentification"] = {"applied": deid, "items_removed": len(phi), "types": sorted({p["type"] for p in phi})}
    return text, res


def _resolve_patient(patient_id, patient):
    if patient_id:
        if not db.get_patient(patient_id):
            raise HTTPException(404, "Patient not found")
        return patient_id
    p = patient or PatientIn()
    return db.create_patient(p.name, p.age, p.sex, p.mrn)


def _read_upload(f: UploadFile, data: bytes):
    name = (f.filename or "note.txt").lower()
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"{f.filename}: file larger than {MAX_FILE_MB} MB")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    if name.endswith((".txt", ".md", ".text", ".csv")):
        for enc in ("utf-8", "latin-1"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
    raise HTTPException(415, f"{f.filename}: unsupported file type (use .txt, .pdf or .docx)")


def patient_summary(pid):
    ents = db.patient_entities(pid)
    out = {"problems": {}, "medications": {}, "allergies": {}, "symptoms": {}, "treatments": {}, "family_history": {}}
    for e in ents:
        key = e["concept_name"]
        codes = {k: e[k] for k in ("icd10", "snomed", "rxnorm") if e.get(k)}
        if e["experiencer"] == "family":
            if e["assertion"] != "negated":
                out["family_history"][key] = {"name": key, **codes}
            continue
        if e["assertion"] == "negated":
            continue
        attrs = json.loads(e["attributes"] or "{}")
        if attrs.get("role") == "allergic reaction":
            continue
        base = {"name": key, **codes, "last_seen": e["note_date"], "note_id": e["note_id"]}
        if e["type"] == "DISEASE":
            prev = out["problems"].get(key, {"mentions": 0, "first_seen": e["note_date"]})
            status = "suspected" if e["assertion"] == "uncertain" else ("history" if e["temporality"] == "historical" else "active")
            if prev.get("status") == "active" and status != "active":
                status = "active"
            out["problems"][key] = {**prev, **base, "status": status, "mentions": prev["mentions"] + 1}
        elif e["type"] == "MEDICATION":
            prev = out["medications"].get(key, {})
            merged = {**prev, **base, **{k: v for k, v in attrs.items() if v}}
            out["medications"][key] = merged
        elif e["type"] == "ALLERGY":
            prev = out["allergies"].get(key, {"reactions": []})
            out["allergies"][key] = {**base, "reactions": sorted(set(prev["reactions"] + attrs.get("reactions", [])))}
        elif e["type"] == "SYMPTOM":
            prev = out["symptoms"].get(key, {"mentions": 0})
            out["symptoms"][key] = {**base, "mentions": prev["mentions"] + 1}
        elif e["type"] == "TREATMENT":
            out["treatments"][key] = {**base, "status": e["temporality"]}
    return {k: list(v.values()) for k, v in out.items()}


# ------------------------------------------------------------------ API
@app.get("/api/health", tags=["System"])
def health():
    pipe = get_pipeline()
    return {"status": "ok", "pipeline_version": PIPELINE_VERSION, "ml_ner_loaded": pipe.has_ner,
            "knowledge_base_concepts": len(get_kb().concepts), "notes_stored": db.count_notes(),
            "live_terminology": online.status()}


@app.get("/api/model", tags=["System"])
def model_card():
    pipe = get_pipeline()
    ev_path = os.path.join(BASE, "models", "evaluation.json")
    evaluation = json.load(open(ev_path)) if os.path.exists(ev_path) else None
    kb = get_kb()
    from collections import Counter
    return {"ml_ner": pipe.model_info.get("ml_model"), "evaluation": evaluation,
            "knowledge_base": {**kb.meta, "concepts": len(kb.concepts), "by_type": Counter(c["type"] for c in kb.concepts),
                               "surface_forms": len(kb.synonym_index), "interaction_rules": len(kb.interactions),
                               "cross_reactivity_rules": len(kb.cross_reactivity)}}


@app.post("/api/extract", tags=["Extraction"], dependencies=[Depends(check_key)])
def extract(body: ExtractIn):
    """Extract entities from a note without saving it."""
    _, res = _process(body.text, body.deidentify, body.live_terminology)
    return res


@app.post("/api/notes", tags=["Notes"], dependencies=[Depends(check_key)])
def create_note(body: NoteIn):
    """Process a note and store it in the patient's record."""
    pid = _resolve_patient(body.patient_id, body.patient)
    text, res = _process(body.text, body.deidentify)
    nid = db.save_note(pid, body.title or "Clinical note", body.note_type, "typed", text, res, body.deidentify)
    db.audit("note.create", f"note={nid} patient={pid} entities={res['stats']['entities']}")
    return {"note_id": nid, "patient_id": pid, **res}


@app.post("/api/notes/upload", tags=["Notes"], dependencies=[Depends(check_key)])
async def upload_notes(files: List[UploadFile] = File(...), patient_id: Optional[int] = Form(None),
                       patient_name: Optional[str] = Form(None), patient_age: Optional[int] = Form(None),
                       patient_sex: Optional[str] = Form(None), note_type: str = Form("Clinical note"),
                       deidentify_text: bool = Form(False)):
    """Batch upload of .txt / .pdf / .docx notes. All files go to one patient (existing or new)."""
    pid = _resolve_patient(patient_id, PatientIn(name=patient_name, age=patient_age, sex=patient_sex))
    out = []
    for f in files:
        data = await f.read()
        try:
            raw = _read_upload(f, data)
            text, res = _process(raw, deidentify_text)
            nid = db.save_note(pid, f.filename, note_type, f"upload:{f.filename}", text, res, deidentify_text)
            out.append({"file": f.filename, "note_id": nid, "entities": res["stats"]["entities"], "alerts": len(res["alerts"])})
        except HTTPException as e:
            out.append({"file": f.filename, "error": e.detail})
    db.audit("note.upload", f"patient={pid} files={len(files)}")
    return {"patient_id": pid, "results": out}


@app.get("/api/notes", tags=["Notes"], dependencies=[Depends(check_key)])
def notes(patient_id: Optional[int] = None, limit: int = 200):
    return db.list_notes(patient_id, limit)


@app.get("/api/notes/{nid}", tags=["Notes"], dependencies=[Depends(check_key)])
def note(nid: int):
    n = db.get_note(nid)
    if not n:
        raise HTTPException(404, "Note not found")
    return n


@app.delete("/api/notes/{nid}", tags=["Notes"], dependencies=[Depends(check_key)])
def remove_note(nid: int):
    db.delete_note(nid)
    db.audit("note.delete", nid)
    return {"deleted": nid}


@app.post("/api/notes/{nid}/reprocess", tags=["Notes"], dependencies=[Depends(check_key)])
def reprocess(nid: int):
    """Re-run the current pipeline on a stored note (e.g. after a model update)."""
    n = db.get_note(nid)
    if not n:
        raise HTTPException(404, "Note not found")
    _, res = _process(n["text"])
    db.delete_note(nid)
    new_id = db.save_note(n["patient_id"], n["title"], n["note_type"], n["source"], n["text"], res, bool(n["deidentified"]))
    db.audit("note.reprocess", f"{nid}->{new_id}")
    return {"note_id": new_id, **res}


@app.get("/api/notes/{nid}/export", tags=["Export"], dependencies=[Depends(check_key)])
def export_note(nid: int, format: str = Query("json", pattern="^(json|csv|fhir)$")):
    n = db.get_note(nid)
    if not n:
        raise HTTPException(404, "Note not found")
    res = n["result"]
    if format == "fhir":
        bundle = to_fhir([({"id": nid}, res)], db.get_patient(n["patient_id"]))
        return JSONResponse(bundle, headers={"Content-Disposition": f'attachment; filename="note_{nid}_fhir.json"'})
    if format == "csv":
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["entity", "type", "concept", "icd10", "snomed", "rxnorm", "assertion", "experiencer", "temporality",
                    "section", "dose", "route", "frequency", "duration", "status", "source", "confidence"])
        for e in res["entities"]:
            c = e.get("concept") or {}
            a = e.get("attributes") or {}
            w.writerow([e["text"], e["type"], c.get("name"), c.get("icd10"), c.get("snomed"), c.get("rxnorm"), e["assertion"],
                        e["experiencer"], e["temporality"], e["section"], a.get("dose"), a.get("route"), a.get("frequency"),
                        a.get("duration"), a.get("status"), e["source"], e["confidence"]])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="note_{nid}_entities.csv"'})
    return JSONResponse(res, headers={"Content-Disposition": f'attachment; filename="note_{nid}.json"'})


@app.post("/api/patients", tags=["Patients"], dependencies=[Depends(check_key)])
def new_patient(p: PatientIn):
    pid = db.create_patient(p.name, p.age, p.sex, p.mrn)
    db.audit("patient.create", pid)
    return db.get_patient(pid)


@app.get("/api/patients", tags=["Patients"], dependencies=[Depends(check_key)])
def patients():
    return db.list_patients()


@app.get("/api/patients/{pid}", tags=["Patients"], dependencies=[Depends(check_key)])
def patient(pid: int):
    p = db.get_patient(pid)
    if not p:
        raise HTTPException(404, "Patient not found")
    return {"patient": p, "summary": patient_summary(pid), "alerts": db.patient_alerts(pid), "notes": db.list_notes(pid)}


@app.delete("/api/patients/{pid}", tags=["Patients"], dependencies=[Depends(check_key)])
def remove_patient(pid: int):
    db.delete_patient(pid)
    db.audit("patient.delete", pid)
    return {"deleted": pid}


@app.get("/api/patients/{pid}/export", tags=["Export"], dependencies=[Depends(check_key)])
def export_patient(pid: int):
    p = db.get_patient(pid)
    if not p:
        raise HTTPException(404, "Patient not found")
    results = [({"id": n["id"]}, db.get_note(n["id"])["result"]) for n in db.list_notes(pid)]
    return JSONResponse(to_fhir(results, p), headers={"Content-Disposition": f'attachment; filename="patient_{pid}_fhir.json"'})


@app.get("/api/analytics", tags=["Analytics"], dependencies=[Depends(check_key)])
def analytics():
    return db.analytics()


@app.get("/api/search", tags=["Analytics"], dependencies=[Depends(check_key)])
def search(q: str, type: Optional[str] = None):
    """Find notes/patients that mention a concept, entity text or code (e.g. 'metformin', 'E11', 'asthma')."""
    return db.search(q, type)


@app.get("/api/terminology/search", tags=["Terminology"], dependencies=[Depends(check_key)])
def terminology(q: str, type: Optional[str] = None, live: bool = True):
    """Search the local knowledge base and (optionally) the live NLM ICD-10-CM / RxNorm services."""
    res = {"knowledge_base": get_kb().search(q, 10, type)}
    if live:
        res["icd10_live"] = online.icd10_search(q)
        rx = online.rxnorm_lookup(q)
        res["rxnorm_live"] = [rx] if rx else []
        res["live_status"] = online.status()
    return res


@app.get("/api/audit", tags=["System"], dependencies=[Depends(check_key)])
def audit_log(limit: int = 100):
    return db.audit_log(limit)


@app.get("/api/samples", tags=["System"])
def samples():
    d = os.path.join(BASE, "samples")
    out = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".txt"):
            out.append({"name": f.replace(".txt", "").replace("_", " ").title(), "text": open(os.path.join(d, f), encoding="utf-8").read()})
    return out


# ------------------------------------------------------------------ startup & UI
SEED = [
    ("Ramesh Kumar", 58, "Male", "discharge_summary_mi.txt", "Discharge summary"),
    ("Anita Sharma", 67, "Female", "copd_pneumonia.txt", "Admission note"),
    ("Kiran Rao", 45, "Male", "dka.txt", "Emergency note"),
    ("Priya Nair", 28, "Female", "asthma.txt", "Clinic note"),
    ("Suresh Patil", 72, "Male", "heart_failure_ckd.txt", "Progress note"),
    ("Meena Iyer", 34, "Female", "uti.txt", "Clinic note"),
]


@app.on_event("startup")
def startup():
    db.init()
    pipe = get_pipeline()
    log.info("Pipeline ready (ML NER loaded: %s, KB concepts: %d)", pipe.has_ner, len(get_kb().concepts))
    if db.count_notes() == 0 and os.environ.get("SEED_DEMO_DATA", "1") == "1":
        for name, age, sex, fname, ntype in SEED:
            path = os.path.join(BASE, "samples", fname)
            if os.path.exists(path):
                pid = db.create_patient(name, age, sex)
                text = open(path, encoding="utf-8").read()
                res = pipe.process(text, use_online=False)
                db.save_note(pid, ntype, ntype, "demo", text, res)
        db.audit("seed", "demo patients loaded")
        log.info("Demo data loaded")


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print(f"\n  MedExtract running at http://127.0.0.1:{port}   (API docs: http://127.0.0.1:{port}/docs)\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
