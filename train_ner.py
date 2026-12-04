"""Trains the clinical NER model (spaCy) and registers it with its evaluation metrics.

Run:  python training/train_ner.py          (about 1-3 minutes on a laptop CPU)
"""
import json
import os
import random
import sys
import time
from datetime import datetime

import spacy
from spacy.training import Example
from spacy.util import minibatch, compounding

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
CORPUS = os.path.join(BASE, "training", "corpus")
MODEL_DIR = os.path.join(BASE, "models", "clinical_ner")
REGISTRY = os.path.join(BASE, "models", "registry.json")
EPOCHS = int(os.environ.get("NER_EPOCHS", "12"))
LABELS = ["DISEASE", "SYMPTOM", "MEDICATION", "TREATMENT", "ALLERGEN"]


def load(name):
    path = os.path.join(CORPUS, name)
    if not os.path.exists(path):
        import subprocess
        subprocess.run([sys.executable, os.path.join(BASE, "training", "generate_corpus.py")], check=True)
    with open(path) as f:
        return json.load(f)


def to_examples(nlp, data):
    out = []
    for d in data:
        doc = nlp.make_doc(d["text"])
        ents = []
        for s, e, l in d["entities"]:
            span = doc.char_span(s, e, label=l, alignment_mode="contract")
            if span is not None:
                ents.append((span.start_char, span.end_char, l))
        out.append(Example.from_dict(doc, {"entities": ents}))
    return out


def main():
    random.seed(7)
    spacy.util.fix_random_seed(7)
    train_data, test_data = load("train.json"), load("test.json")
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    for l in LABELS:
        ner.add_label(l)
    train_ex = to_examples(nlp, train_data)
    test_ex = to_examples(nlp, test_data)
    optimizer = nlp.initialize(lambda: train_ex)
    t0 = time.time()
    history = []
    for epoch in range(EPOCHS):
        random.shuffle(train_ex)
        losses = {}
        for batch in minibatch(train_ex, size=compounding(8.0, 64.0, 1.4)):
            nlp.update(batch, drop=0.25, sgd=optimizer, losses=losses)
        scores = nlp.evaluate(test_ex)
        history.append({"epoch": epoch + 1, "loss": round(float(losses["ner"]), 2), "test_f1": round(float(scores["ents_f"]), 4)})
        print(f"epoch {epoch+1:2d}  loss {losses['ner']:8.2f}  test F1 {scores['ents_f']:.3f}")

    scores = nlp.evaluate(test_ex)
    per_type = {k: {m: round(float(v[m]), 4) for m in ("p", "r", "f")} for k, v in (scores.get("ents_per_type") or {}).items()}
    os.makedirs(MODEL_DIR, exist_ok=True)
    nlp.to_disk(MODEL_DIR)

    reg = {"versions": []}
    if os.path.exists(REGISTRY):
        with open(REGISTRY) as f:
            reg = json.load(f)
    version = len(reg["versions"]) + 1
    meta = {
        "model": "clinical_ner", "version": version, "framework": f"spaCy {spacy.__version__}",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "epochs": EPOCHS,
        "train_sentences": len(train_ex), "test_sentences": len(test_ex),
        "evaluation": "held-out sentences containing only terms unseen during training",
        "precision": round(float(scores["ents_p"]), 4), "recall": round(float(scores["ents_r"]), 4), "f1": round(float(scores["ents_f"]), 4),
        "per_type": per_type, "history": history, "train_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(MODEL_DIR, "training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    reg["versions"].append({k: meta[k] for k in ("version", "trained_at", "precision", "recall", "f1")})
    reg["production"] = version
    with open(REGISTRY, "w") as f:
        json.dump(reg, f, indent=2)
    print(f"\nModel v{version} saved to {MODEL_DIR}")
    print(f"Unseen-term test set: P={meta['precision']:.3f} R={meta['recall']:.3f} F1={meta['f1']:.3f}")
    for k, v in per_type.items():
        print(f"  {k:11s} P={v['p']:.3f} R={v['r']:.3f} F1={v['f']:.3f}")


if __name__ == "__main__":
    main()
