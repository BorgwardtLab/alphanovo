# AlphaNovo Singularity/Apptainer container for MareNostrum 5
#
# Build:
#   docker build -t alphanovo:latest -f containers/Dockerfile .
#
# Convert to .sif:
#   singularity build containers/alphanovo.sif docker-daemon://alphanovo:latest
#
# The container includes all dependencies frozen from uv.lock.
# GPU access is provided at runtime via `singularity exec --nv`.

FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies (Python 3.12 from deadsnakes PPA)
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    git \
    curl \
    ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Make python3.12 the default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Copy project files
WORKDIR /opt/alphanovo
COPY pyproject.toml uv.lock ./
COPY alphanovo/ ./alphanovo/
COPY scripts/ ./scripts/
COPY config/ ./config/
COPY experiments/ ./experiments/

# Install dependencies (frozen from lock file)
RUN uv pip install --system --no-cache -e "."

# Verify installation
RUN python -c "import torch; import lightning; import alphanovo; print('Container build OK')"
