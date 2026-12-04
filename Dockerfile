FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=8000
COPY medextract_src.zip /tmp/src.zip
RUN python -m zipfile -e /tmp/src.zip /app && rm /tmp/src.zip
WORKDIR /app
RUN pip install --no-cache-dir -r requirements.txt
# train the NER model, evaluate it and run the tests while building the image
RUN python training/generate_corpus.py \
 && python training/train_ner.py \
 && python evaluation/evaluate.py \
 && LIVE_TERMINOLOGY=0 python -m pytest -q
EXPOSE 8000
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}
