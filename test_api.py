"""API tests with FastAPI's TestClient. Run: python -m pytest -q"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["LIVE_TERMINOLOGY"] = "0"
os.environ["SEED_DEMO_DATA"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

import app as server  # noqa: E402


def test_full_flow():
    with TestClient(server.app) as c:
        assert c.get("/api/health").json()["status"] == "ok"
        r = c.post("/api/notes", json={"text": "Asthma with wheezing. Continue albuterol 2 puffs PRN. Allergic to aspirin.",
                                       "patient": {"name": "Test", "age": 30, "sex": "Female"}})
        assert r.status_code == 200
        nid, pid = r.json()["note_id"], r.json()["patient_id"]
        p = c.get(f"/api/patients/{pid}").json()
        assert any(x["name"] == "Asthma" for x in p["summary"]["problems"])
        assert any(x["name"] == "Aspirin" for x in p["summary"]["allergies"])
        assert c.get("/api/search?q=albuterol").json()
        b = c.get(f"/api/notes/{nid}/export?format=fhir").json()
        types = {e["resource"]["resourceType"] for e in b["entry"]}
        assert {"Patient", "Condition", "MedicationStatement", "AllergyIntolerance"} <= types
        assert c.get(f"/api/notes/{nid}/export?format=csv").text.startswith("entity,type")
        files = {"files": ("note.txt", b"Diagnosis: migraine. Started sumatriptan 50 mg PRN.", "text/plain")}
        up = c.post("/api/notes/upload", files=files, data={"patient_id": str(pid)}).json()
        assert up["results"][0]["entities"] >= 2
        assert c.get("/api/analytics").json()["totals"]["notes"] == 2
        assert c.post("/api/extract", json={"text": ""}).status_code == 400
