FROM python:3.10-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_PACKAGES="torch torchaudio"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="6.0;7.0;7.5;8.0;8.6;8.9;9.0;12.0" \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt LICENSE README.md README.ru.md ./
COPY rvc_python ./rvc_python

# fairseq==0.12.2 depends on omegaconf<2.1 whose metadata requires pip<24.1 on Python 3.10
RUN pip install --upgrade "pip<24.1" && \
    pip install ${TORCH_PACKAGES} --index-url ${TORCH_INDEX_URL} && \
    pip install --no-build-isolation .

EXPOSE 5050

CMD ["python", "-m", "rvc_python", "api", "-p", "5050", "-l", "-md", "/app/rvc_models"]
