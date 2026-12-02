FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd -m -u 1000 user

WORKDIR /home/user/app

COPY --chown=user:user HomeRepair-AI/requirements.txt /home/user/app/requirements.txt

# Cài PyTorch bản CPU trước để không kéo bản CUDA nặng; requirements.txt chỉ ghi "torch" nên sẽ giữ nguyên bản CPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /home/user/app/requirements.txt

COPY --chown=user:user HomeRepair-AI/ /home/user/app/

RUN mkdir -p /home/user/.cache/huggingface /home/user/app/models && \
    chown -R user:user /home/user

USER user

ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/user/.cache/huggingface \
    REVIEW_AI_MODEL_DIR=/home/user/app/models

# Mặc định (repo HF public): tải sẵn model lúc build để giảm cold start.
# Nếu repo HF là private: truyền --build-arg PRELOAD_MODEL=false và cấu hình HF_TOKEN ở runtime Secrets.
ARG PRELOAD_MODEL=true
ARG REVIEW_AI_HF_REPO=khanhdinhthpt/Repair-FixHome
ARG REVIEW_AI_HF_REVISION=
ENV REVIEW_AI_HF_REPO=${REVIEW_AI_HF_REPO} \
    REVIEW_AI_HF_REVISION=${REVIEW_AI_HF_REVISION}

RUN if [ "$PRELOAD_MODEL" = "true" ]; then \
        python -c "from common import ensure_models; ensure_models()" && \
        python -c "from underthesea import word_tokenize; word_tokenize('thợ sửa tốt', format='text')"; \
    fi

EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
