FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TORCHDYNAMO_DISABLE=1

WORKDIR /app

RUN pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# 견종 분류 가중치(model.safetensors)는 .gitignore 대상이라 CI 체크아웃에는 없다.
# 이미지에 포함하려면 가중치가 있는 환경에서 빌드하고, 아니면 EC2에서 BREED_MODEL_DIR로
# 가중치 디렉터리를 볼륨 마운트해야 한다. 빠뜨리면 분석이 실패하므로 빌드 로그에 남긴다.
RUN if [ -f services/llm/assets/model/model.safetensors ]; then \
      echo "breed model weights: included in image"; \
    else \
      echo "WARNING: breed model weights NOT in image - mount them and set BREED_MODEL_DIR"; \
    fi

RUN useradd -m appuser && mkdir -p /app/.cache/huggingface && chown -R appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]