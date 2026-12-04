"""Converts extraction results into an HL7 FHIR R4 Bundle (JSON)."""
import uuid
from datetime import datetime, timezone

ICD = "http://hl7.org/fhir/sid/icd-10-cm"
SNOMED = "http://snomed.info/sct"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"


def _codeable(concept, text):
    coding = []
    c = concept or {}
    if c.get("snomed"):
        coding.append({"system": SNOMED, "code": c["snomed"], "display": c.get("name")})
    if c.get("icd10"):
        coding.append({"system": ICD, "code": c["icd10"], "display": c.get("name")})
    if c.get("rxnorm"):
        coding.append({"system": RXNORM, "code": c["rxnorm"], "display": c.get("name")})
    return {"coding": coding, "text": c.get("name") or text}


def _ref(rtype, rid):
    return {"reference": f"urn:uuid:{rid}", "type": rtype}


def to_fhir(results, patient=None):
    """results: list of (note_meta, extraction_result)."""
    now = datetime.now(timezone.utc).isoformat()
    pid = str(uuid.uuid4())
    entries = []
    p = patient or {}
    pat = {"resourceType": "Patient", "id": pid, "identifier": [{"system": "urn:medextract:mrn", "value": p.get("mrn") or "unknown"}]}
    if p.get("name"):
        pat["name"] = [{"text": p["name"]}]
    if p.get("sex"):
        pat["gender"] = {"m": "male", "male": "male", "f": "female", "female": "female"}.get(str(p["sex"]).lower(), "unknown")
    entries.append(pat)
    subj = _ref("Patient", pid)

    for meta, res in results:
        for e in res.get("entities", []):
            if e.get("experiencer") == "family":
                continue
            rid = str(uuid.uuid4())
            code = _codeable(e.get("concept"), e["text"])
            ext = [{"url": "urn:medextract:source-text", "valueString": e["text"]},
                   {"url": "urn:medextract:note", "valueString": str(meta.get("id", ""))}]
            t = e["type"]
            if t == "DISEASE":
                ver = {"negated": "refuted", "uncertain": "provisional"}.get(e["assertion"], "confirmed")
                clin = "resolved" if e["temporality"] == "historical" else "active"
                r = {"resourceType": "Condition", "id": rid, "subject": subj, "code": code, "recordedDate": now,
                     "verificationStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-ver-status", "code": ver}]},
                     "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-category", "code": "problem-list-item"}]}]}
                if ver != "refuted":
                    r["clinicalStatus"] = {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": clin}]}
            elif t == "SYMPTOM":
                r = {"resourceType": "Observation", "id": rid, "status": "final", "subject": subj, "code": code,
                     "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "exam"}]}],
                     "valueBoolean": e["assertion"] != "negated", "effectiveDateTime": now}
            elif t == "MEDICATION":
                st = e.get("attributes", {}).get("status")
                status = {"stopped": "stopped", "not taking": "not-taken", "planned": "intended", "started": "active"}.get(st, "active")
                a = e.get("attributes", {})
                dosage_text = " ".join(x for x in [a.get("dose"), a.get("route"), a.get("frequency"), ("for " + a["duration"]) if a.get("duration") else None] if x)
                r = {"resourceType": "MedicationStatement", "id": rid, "status": status, "subject": subj,
                     "medicationCodeableConcept": code, "dateAsserted": now}
                if dosage_text:
                    r["dosage"] = [{"text": dosage_text}]
            elif t == "ALLERGY":
                if e["assertion"] == "negated":
                    continue
                r = {"resourceType": "AllergyIntolerance", "id": rid, "patient": subj, "code": code, "recordedDate": now,
                     "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical", "code": "active"}]},
                     "category": ["medication" if e.get("substance_type") == "Drug" else "food" if e.get("substance_type") == "Food" else "environment"]}
                if e.get("reactions"):
                    r["reaction"] = [{"manifestation": [{"text": x} for x in e["reactions"]]}]
            elif t == "TREATMENT":
                planned = e["temporality"] == "planned"
                r = {"resourceType": "ServiceRequest" if planned else "Procedure", "id": rid, "subject": subj, "code": code,
                     "status": "active" if planned else "completed"}
                if planned:
                    r["intent"] = "plan"
            else:
                continue
            r["extension"] = ext
            entries.append(r)

    return {"resourceType": "Bundle", "id": str(uuid.uuid4()), "type": "collection", "timestamp": now,
            "entry": [{"fullUrl": f"urn:uuid:{r['id']}", "resource": r} for r in entries]}
