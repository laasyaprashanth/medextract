# MedExtract - Clinical NLP Platform

Extracts diseases, symptoms, medications, allergies and treatments from unstructured clinical notes.
Named Entity Recognition (knowledge base + trained spaCy model), negation/uncertainty/family-history context,
relation extraction (drug -> dose/route/frequency, therapy -> TREATS -> condition, allergy -> reaction),
terminology mapping (ICD-10-CM, SNOMED CT, RxNorm + live NLM lookup), safety alerts, patient records,
dashboard, FHIR R4 export, REST API (/docs).

## Run on Windows
1. Double-click 1_setup.bat (once)
2. Double-click 2_run_app.bat -> http://127.0.0.1:8000

## Deploy on Render (free)
Upload ALL files AND folders (nlp, static, data, samples, training, evaluation, tests) to a new GitHub repo.
Render -> New -> Web Service -> pick repo -> Language: Docker -> Instance: Free -> Deploy.

## Evaluation (blind test set, hand-annotated notes)
Full hybrid pipeline: precision 0.86, recall 0.97, F1 0.92. Negation/uncertainty accuracy 100%.
