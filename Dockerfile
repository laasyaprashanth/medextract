FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PORT=8000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build-time ML pipeline: generate corpus -> train NER model -> evaluate -> run tests.
# The image only builds if all tests pass.
RUN python training/generate_corpus.py \
 && python training/train_ner.py \
 && python evaluation/evaluate.py \
 && LIVE_TERMINOLOGY=0 python -m pytest -q

EXPOSE 8000
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}
