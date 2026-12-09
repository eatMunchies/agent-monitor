# Build context is the repo root (see docker-compose.yml), so monitor/ is shared
# with training/ and eval/ instead of copied.
FROM python:3.12-slim-bookworm

ARG WITH_ENCODER=0
# The encoder's base model is fetched here, at build time, and the container then runs
# with the Hub offline: startup used to hang for minutes whenever huggingface.co did not
# resolve. A checkpoint trained on a different base needs a rebuild with ENCODER_BASE set.
ARG ENCODER_BASE=answerdotai/ModernBERT-base
ENV HF_HOME=/opt/hf
WORKDIR /app
COPY gateway/requirements.txt gateway/requirements-encoder.txt gateway/
RUN pip install --no-cache-dir -r gateway/requirements.txt \
 && if [ "$WITH_ENCODER" = "1" ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.0 \
      && pip install --no-cache-dir transformers==4.51.3 \
      && python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('$ENCODER_BASE'); AutoModel.from_pretrained('$ENCODER_BASE')" \
      && chmod -R a+rX /opt/hf; \
    fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY monitor/ monitor/
COPY gateway/ gateway/
# policy/ and models/ are mounted read-only by compose so edits do not need a rebuild.

RUN useradd --uid 10001 --create-home gateway && mkdir -p /logs && chown gateway /logs
USER gateway
EXPOSE 8080
CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8080"]
