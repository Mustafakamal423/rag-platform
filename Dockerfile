FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 RAG_DATA=/data RAG_MODELS=/models
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements.lock
COPY app ./app
COPY eval/results.json eval/demo_results.json ./eval/
RUN useradd -m rag && mkdir -p /data /models && chown rag /data /models
USER rag
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','8000'))" || exit 1
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
