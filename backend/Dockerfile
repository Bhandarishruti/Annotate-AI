FROM python:3.11-slim
WORKDIR /srv
# CPU build of PyTorch (Docker on macOS cannot use the Apple GPU; run natively for MPS, see README)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ml.txt
COPY app ./app
ENV DATA_DIR=/data HF_HOME=/data/hf_cache
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
