FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.10.2 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git libgomp1 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 1000 demo \
    && install -d -o demo -g demo /home/demo/app

USER demo
WORKDIR /home/demo/app
ENV HOME=/home/demo HOST=0.0.0.0 PORT=7860 MPLBACKEND=Agg \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    ALPHANOVO_CHECKPOINT=/home/demo/models/alphanovo.ckpt \
    MIRROR_PYTHON=/home/demo/figures/bin/python
ARG ALPHANOVO_REVISION=a89981d12ee6c1eaf836acd40fa0c6ecaac88fe4
RUN git init plotting && git -C plotting fetch --depth 1 https://github.com/MannLabs/alphanovo.git "$ALPHANOVO_REVISION" \
    && git -C plotting checkout --detach FETCH_HEAD
RUN uv venv --python 3.13 /home/demo/inference && uv pip install --no-cache \
    --python /home/demo/inference/bin/python --torch-backend cpu ./plotting aiohttp==3.14.5
RUN uv venv --python 3.12 /home/demo/figures \
    && VIRTUAL_ENV=/home/demo/figures uv sync --no-cache --active --locked --python 3.12 --script plotting/scripts/mirror_plot.py
RUN mkdir -p /home/demo/models /home/demo/peptdeep/pretrained_models \
    && curl -fsSL --retry 4 https://huggingface.co/MannLabs/alphanovo/resolve/cf86cb605d4497d0f0ad978373215d25d3b3b799/alphanovo.ckpt -o "$ALPHANOVO_CHECKPOINT" \
    && echo "17c32a0f4c535d97bf58b5e25749ad34e6636b5fda5ac56b0b23a3103d9a1a57  $ALPHANOVO_CHECKPOINT" | sha256sum -c - \
    && curl -fsSL --retry 4 https://github.com/MannLabs/alphapeptdeep/releases/download/pre-trained-models/pretrained_models_v3.zip -o /home/demo/peptdeep/pretrained_models/pretrained_models_v3.zip \
    && echo "345cb24154843ad320181b6feaeaf6e7a284d88f1b52dfe9648e0aa5d594b958  /home/demo/peptdeep/pretrained_models/pretrained_models_v3.zip" | sha256sum -c -
COPY --chown=demo:demo *.html *.ipynb *.zip *.py ./
COPY --chown=demo:demo examples/ examples/
EXPOSE 7860
CMD ["/home/demo/inference/bin/python", "app.py"]
