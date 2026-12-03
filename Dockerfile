# The runtime follows ebird-diffusion/event_reconstruction_baselines: one
# visible GPU, CUDA 12.1, and PyTorch 2.1.2.
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        tmux \
        vim \
    && rm -rf /var/lib/apt/lists/*

# Keep NumPy below 2.x for compatibility with the PyTorch 2.1 image and use
# headless OpenCV because this project only reads/writes images on the server.
COPY requirements.txt /tmp/facial-analysis-requirements.txt
RUN pip install --no-cache-dir -r /tmp/facial-analysis-requirements.txt

WORKDIR /app/facial-analysis
COPY . /app/facial-analysis

RUN mkdir -p \
        /app/datasets/raw_data/facial-analysis \
        /app/datasets/processed_data/facial-analysis \
        /app/output \
        /app/faceptor

ENV PYTHONPATH=/app/facial-analysis \
    DATA_ROOT=/app/datasets/raw_data/facial-analysis \
    FACIAL_ANALYSIS_RAW_DATA=/app/datasets/raw_data/facial-analysis \
    FACIAL_ANALYSIS_PROCESSED_DATA=/app/datasets/processed_data/facial-analysis \
    FACIAL_ANALYSIS_OUTPUT=/app/output \
    PERSISTENT_ROOT=/app/output \
    HF_HOME=/app/datasets/raw_data/facial-analysis/hf_cache \
    HF_HUB_CACHE=/app/datasets/raw_data/facial-analysis/hf_cache/hub

CMD ["bash"]
