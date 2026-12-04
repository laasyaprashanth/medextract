"""Generates an annotated clinical-sentence corpus for training the NER model.

Terms come from the knowledge base. Concepts are split 80/20 into train/test, so the
test set only contains terms the model has never seen -> it measures generalization,
not memorization.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nlp.knowledge import get_kb  # noqa: E402

random.seed(13)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")

TEMPLATES = [
    "Patient presents with {S} and {S} for the past {N} days.",
    "{AGE} year old {SEX} with a history of {D} and {D} presents with {S}.",
    "Chief complaint: {S}.",
    "Denies {S}, {S} or {S}.",
    "No {S} or {S} reported.",
    "Past medical history significant for {D}, {D} and {D}.",
    "PMH: {D}, {D}.",
    "Known case of {D} on {M} {DOSE} {FREQ}.",
    "She was started on {M} {DOSE} {ROUTE} {FREQ} for {D}.",
    "He takes {M} {DOSE} {FREQ} and {M} {DOSE} {FREQ}.",
    "Continue {M} {DOSE} {FREQ}.",
    "Discontinue {M} due to {S}.",
    "Allergic to {A}, which causes {S}.",
    "Allergies: {A} ({S}), {A}.",
    "Drug allergy to {MA} - {S}.",
    "Assessment: {D}, likely secondary to {D}.",
    "Impression: {D} with {S}.",
    "Diagnosis: {D}.",
    "Plan: start {M} {DOSE} {FREQ} and refer for {T}.",
    "Recommend {T} for {D}.",
    "Patient underwent {T} for {D} in {YEAR}.",
    "Status post {T}.",
    "The {S} improved after {M} was given.",
    "Complains of {S} associated with {S}.",
    "Family history of {D} in mother.",
    "Father died of {D}.",
    "{D} is well controlled on {M}.",
    "Rule out {D}.",
    "Possible {D}; will obtain further workup.",
    "Reports intermittent {S} worse at night.",
    "Treated with {M} and {T}.",
    "Advised {T} and {T}.",
    "Prescribed {M} {DOSE} {ROUTE} {FREQ} for {DUR}.",
    "Admitted with {D} and treated with {M} {ROUTE}.",
    "Her {D} was managed with {M}.",
    "Experienced {S} after taking {M}.",
    "{S}, {S} and {S} for one week.",
    "History of {D}, currently on {M} and {M}.",
    "Scheduled for {T} next week.",
    "Increase {M} to {DOSE} {FREQ}.",
    "Hold {M} before surgery.",
    "Medications: {M} {DOSE} {FREQ}, {M} {DOSE} {FREQ}.",
    "No known history of {D}.",
    "Patient with {D} complicated by {D}.",
]
NOISE = [
    "Vitals: BP 130/80, HR 88, RR 18, SpO2 97% on room air.",
    "General: alert and oriented, in no acute distress.",
    "Lungs clear to auscultation bilaterally.",
    "Abdomen soft, non tender, bowel sounds present.",
    "Patient was counseled and agreed with the plan.",
    "Labs reviewed with the patient.",
    "Return to clinic in two weeks.",
    "Heart regular rate and rhythm, no murmurs.",
    "Lives with wife, works as a teacher.",
    "Discussed risks and benefits.",
    "Patient is a reliable historian.",
    "Will review results at the next visit.",
]
LABS = ["Glucose", "Hemoglobin", "WBC", "Platelets", "Sodium", "Potassium", "Creatinine", "BUN", "TSH", "HbA1c",
        "Troponin", "CRP", "ESR", "ALT", "AST", "Bilirubin", "INR", "Lactate", "Cholesterol", "LDL", "Ferritin",
        "Albumin", "Calcium", "Magnesium", "Urea", "Hematocrit", "pH", "pCO2", "Amylase", "Lipase", "D-dimer", "BNP"]
TESTS = ["Rapid strep", "Blood culture", "Urine culture", "Pregnancy test", "Stool test", "Ketones", "Urine dipstick",
         "Malaria smear", "Sputum culture", "Troponin", "ANA"]
SPECIALTIES = ["cardiology", "nephrology", "neurology", "endocrinology", "pulmonology", "gastroenterology", "oncology",
               "orthopedics", "dermatology", "psychiatry", "urology", "rheumatology", "general surgery", "ENT",
               "ophthalmology", "the primary care physician", "physiotherapy department"]
DIAGNOSTICS = ["Chest x-ray", "ECG", "CT scan of the head", "Echocardiogram", "MRI of the spine", "Ultrasound abdomen",
               "Upper endoscopy", "Colonoscopy", "Spirometry", "Holter monitor", "Stress test", "Urinalysis"]
HEADERS = ["Discharge summary:", "Home meds:", "History:", "Labs:", "Vitals:", "Progress note", "Day {N} of admission.",
           "Subjective:", "Objective:", "Examination:", "Investigations:", "Disposition:", "Nursing note"]


def noise_sentence():
    r = random.random()
    lab = lambda: f"{random.choice(LABS)} {round(random.uniform(0.5, 300), random.choice([0, 1]))}"
    if r < 0.25:
        return random.choice([f"{lab()}.", f"Labs: {lab()}, {lab()}.", f"{random.choice(LABS)} elevated at {random.randint(2, 400)}.",
                              f"{lab()}, {lab()} and {lab()}.", f"{random.choice(LABS)} within normal limits."])
    if r < 0.4:
        return f"{random.choice(TESTS)} {random.choice(['positive', 'negative', 'pending'])}."
    if r < 0.55:
        sp = random.choice(SPECIALTIES)
        return random.choice([f"Refer to {sp}.", f"{sp.capitalize()} consulted.", f"Follow up with {sp} in {random.randint(1, 6)} weeks.",
                              f"{sp.capitalize()} to evaluate.", f"Seen by {sp} today."])
    if r < 0.7:
        d = random.choice(DIAGNOSTICS)
        return random.choice([f"{d} was normal.", f"{d} if no improvement.", f"{d} showed no acute findings.", f"Ordered {d.lower()}.",
                              f"{d} pending."])
    if r < 0.82:
        return random.choice(HEADERS).replace("{N}", str(random.randint(1, 9)))
    if r < 0.92:
        return random.choice([f"{random.randint(18, 90)} year old {random.choice(['male', 'female'])}, otherwise healthy.",
                              "Lives alone and is independent.", "Non-smoker, occasional alcohol.", "Increase fluid intake.",
                              "Exposure to dust at work.", "Patient education provided.", "Day 1 then daily for 4 days.",
                              "Stent placed in the LAD.", "Encouraged ambulation.", "No acute distress."])
    return random.choice(NOISE)


DOSES = ["500 mg", "10 mg", "20mg", "40 mg", "1 g", "81 mg", "5 mg", "100 mcg", "2 puffs", "10 units", "250 mg", "0.5 mg"]
FREQS = ["daily", "twice daily", "BID", "TID", "once daily", "at bedtime", "every 6 hours", "PRN", "QID", "weekly"]
ROUTES = ["PO", "IV", "orally", "subcutaneously", "inhaled", "by mouth"]
DURS = ["5 days", "7 days", "2 weeks", "10 days", "1 month"]
LABEL = {"D": "DISEASE", "S": "SYMPTOM", "M": "MEDICATION", "T": "TREATMENT", "A": "ALLERGEN", "MA": "MEDICATION"}


def split_terms():
    kb = get_kb()
    pools = {"D": [], "S": [], "M": [], "T": [], "A": []}
    key = {"DISEASE": "D", "SYMPTOM": "S", "MEDICATION": "M", "TREATMENT": "T", "ALLERGEN": "A"}
    train, test = {k: [] for k in pools}, {k: [] for k in pools}
    for c in kb.concepts:
        k = key[c["type"]]
        target = test if random.random() < 0.2 else train
        forms = [s for s in c["synonyms"] if len(s) > 2]
        target[k].extend(forms)
    return train, test


def surface(term):
    r = random.random()
    if r < 0.15:
        return term.title()
    if r < 0.2 and len(term) <= 5:
        return term.upper()
    if r < 0.3:
        return term[0].upper() + term[1:]
    return term


def fill(tpl, pools):
    text, ents, i = "", [], 0
    while i < len(tpl):
        if tpl[i] == "{":
            j = tpl.index("}", i)
            slot = tpl[i + 1:j]
            if slot in LABEL:
                pool = pools["M"] if slot == "MA" else pools[slot]
                term = surface(random.choice(pool))
                ents.append([len(text), len(text) + len(term), LABEL[slot]])
                text += term
            else:
                text += {"N": str(random.randint(2, 14)), "AGE": str(random.randint(18, 90)),
                         "SEX": random.choice(["male", "female", "man", "woman"]),
                         "DOSE": random.choice(DOSES), "FREQ": random.choice(FREQS),
                         "ROUTE": random.choice(ROUTES), "DUR": random.choice(DURS),
                         "YEAR": str(random.randint(1995, 2025))}[slot]
            i = j + 1
        else:
            text += tpl[i]
            i += 1
    return {"text": text, "entities": ents}


def build(pools, n):
    data = []
    for _ in range(n):
        r = random.random()
        if r < 0.25:
            data.append({"text": noise_sentence(), "entities": []})
        else:
            ex = fill(random.choice(TEMPLATES), pools)
            if random.random() < 0.2:          # entity sentence followed by a non-entity clause
                ex["text"] += " " + noise_sentence()
            data.append(ex)
    return data


if __name__ == "__main__":
    train_terms, test_terms = split_terms()
    os.makedirs(OUT, exist_ok=True)
    train = build(train_terms, 4000)
    test = build(test_terms, 800)
    json.dump(train, open(os.path.join(OUT, "train.json"), "w"), indent=0)
    json.dump(test, open(os.path.join(OUT, "test.json"), "w"), indent=0)
    print(f"train: {len(train)} sentences, test: {len(test)} sentences (test uses only unseen terms)")
    print("example:", train[1])
