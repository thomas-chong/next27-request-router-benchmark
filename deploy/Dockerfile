# LEGACY 2 vCPU local-latency proxy image; not the measured Cloud Run image.
# Do not use for the rehearsal. See Dockerfile.rehearsal and REHEARSAL.md.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" HF_HOME=/opt/hf PORT=8080 TORCH_THREADS=2
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir sentence-transformers scikit-learn numpy
# EmbeddingGemma is gated on Hugging Face: accept the Gemma terms, then pass a token as a build secret:
#   docker build --secret id=hf_token,env=HF_TOKEN -f deploy/Dockerfile .
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN=$(cat /run/secrets/hf_token) python -c "from huggingface_hub import snapshot_download; snapshot_download('google/embeddinggemma-300m')"
ENV HF_HUB_OFFLINE=1
COPY src/config.py src/decision_model.py src/server.py ./
# decision_model.py resolves models/ one level above the source files, i.e. /models here
COPY models/ /models/
CMD ["python", "server.py"]
