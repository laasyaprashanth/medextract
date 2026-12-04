"""Automated tests. Run: python -m pytest -q   (or: python tests/test_pipeline.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LIVE_TERMINOLOGY", "0")

from nlp.deid import deidentify  # noqa: E402
from nlp.pipeline import ClinicalPipeline  # noqa: E402

PIPE = ClinicalPipeline()


def run(text):
    return PIPE.process(text, use_online=False)


def find(res, text):
    return next(e for e in res["entities"] if e["text"].lower() == text.lower())


def test_entity_types_and_codes():
    r = run("Patient with type 2 diabetes and hypertension complains of chest pain. Taking metformin 500 mg BID.")
    assert find(r, "type 2 diabetes")["concept"]["icd10"] == "E11.9"
    assert find(r, "hypertension")["type"] == "DISEASE"
    assert find(r, "chest pain")["type"] == "SYMPTOM"
    assert find(r, "metformin")["concept"]["rxnorm"] == "6809"


def test_abbreviations():
    r = run("PMH: HTN, T2DM, CKD, COPD. Presents with SOB.")
    names = {e["concept"]["name"] for e in r["entities"]}
    assert {"Essential hypertension", "Type 2 diabetes mellitus", "Chronic kidney disease",
            "Chronic obstructive pulmonary disease", "Shortness of breath"} <= names


def test_negation_and_uncertainty():
    r = run("Denies fever, chills or cough. Possible pneumonia.")
    for t in ("fever", "chills", "cough"):
        assert find(r, t)["assertion"] == "negated"
    assert find(r, "pneumonia")["assertion"] == "uncertain"


def test_family_and_history():
    r = run("Father had coronary artery disease. History of asthma. Now presents with wheezing.")
    assert find(r, "coronary artery disease")["experiencer"] == "family"
    assert find(r, "asthma")["temporality"] == "historical"
    assert find(r, "wheezing")["temporality"] == "current"


def test_medication_attributes():
    r = run("Start amoxicillin 500 mg PO TID for 7 days.")
    a = find(r, "amoxicillin")["attributes"]
    assert a["dose"] == "500 mg" and a["route"] == "PO" and a["frequency"] == "TID" and a["duration"] == "7 days"
    assert a["status"] == "started"


def test_allergy_and_reaction():
    r = run("Allergies: Penicillin (hives), peanuts - anaphylaxis.")
    pen = find(r, "Penicillin")
    assert pen["type"] == "ALLERGY" and pen["reactions"] == ["Hives"]
    assert find(r, "peanuts")["type"] == "ALLERGY"
    assert any(x["type"] == "CAUSES_REACTION" for x in r["relations"])


def test_no_known_allergies():
    assert run("Allergies: NKDA.")["allergy_status"] == "No known allergies documented"


def test_treats_relation():
    r = run("Lisinopril 10 mg daily for hypertension.")
    rel = [x for x in r["relations"] if x["type"] == "TREATS"]
    assert rel and rel[0]["source_text"] == "Lisinopril" and rel[0]["target_text"] == "hypertension"


def test_allergy_conflict_alert():
    r = run("Allergic to penicillin. Plan: start amoxicillin 500 mg TID.")
    assert any(a["type"] == "ALLERGY_CONFLICT" and a["severity"] == "high" for a in r["alerts"])


def test_drug_interaction_alert():
    r = run("Medications: warfarin 5 mg daily, ibuprofen 400 mg prn.")
    assert any(a["type"] == "DRUG_INTERACTION" for a in r["alerts"])


def test_misspelling():
    r = run("History of hypertenshun, on metfromin.")
    names = {e["concept"]["name"] for e in r["entities"] if e.get("concept")}
    assert "Essential hypertension" in names and "Metformin" in names


def test_deidentification():
    out, found = deidentify("Patient: John Smith, phone 9876543210, seen by Dr. Rao on 12/03/2026.")
    assert "John Smith" not in out and "9876543210" not in out and "12/03/2026" not in out
    assert {f["type"] for f in found} >= {"NAME", "PHONE", "DATE", "DOCTOR"}


def test_empty_note():
    assert run("   ")["entities"] == []


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except Exception as e:
                fails += 1
                print("FAIL", name, repr(e))
    print("All tests passed" if not fails else f"{fails} test(s) failed")
    sys.exit(1 if fails else 0)
