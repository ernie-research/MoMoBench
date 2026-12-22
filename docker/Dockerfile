# Verifier image for MoMoBench: same Blender 5.0.1 + a Python venv (torch CPU, SigLIP2/DINOv2 baked in)
# + the frozen evaluator under /opt/b3bench/eval_env. Judges are reached over HTTP; no CLI needed.
ARG BASE_REGISTRY=""
FROM ${BASE_REGISTRY}python:3.12-slim-bookworm

# Optional build args for networks where Docker Hub / deb.debian.org / PyPI are slow or blocked (defaults = unchanged):
#   --build-arg BASE_REGISTRY=docker.m.daocloud.io/library/   --build-arg APT_MIRROR=http://mirrors.tuna.tsinghua.edu.cn
#   --build-arg PIP_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple
ARG APT_MIRROR=""
ARG PIP_MIRROR=""

ENV DEBIAN_FRONTEND=noninteractive \
    BLENDER_BIN=/opt/blender/blender \
    B3_HOME=/opt/b3bench \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PATH=/opt/b3venv/bin:/opt/blender:/usr/local/bin:/usr/bin:/bin
RUN if [ -n "$APT_MIRROR" ]; then sed -i "s|http://deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources; fi \
    && apt-get update && apt-get install -y --no-install-recommends \
    bash ca-certificates curl xz-utils ffmpeg xvfb xauth procps util-linux \
    libx11-6 libxi6 libxfixes3 libxrender1 libxxf86vm1 libxkbcommon0 libxext6 \
    libgl1 libegl1 libsm6 libice6 libdbus-1-3 libgomp1 libfontconfig1 \
    libwayland-client0 libwayland-cursor0 libwayland-egl1 libdecor-0-0 \
    fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
COPY docker/install_blender.sh /opt/install_blender.sh
RUN bash /opt/install_blender.sh
COPY docker/requirements-verifier.txt /opt/requirements-verifier.txt
# Three steps on purpose: the PyTorch CPU index also lists numpy/sympy/... (links to files.pythonhosted.org, very slow on
# restricted networks), so it is used ONLY for the torch wheels (--no-deps); every other package comes from the (mirror) index.
RUN python -m venv /opt/b3venv \
    && grep -v '^torch' /opt/requirements-verifier.txt > /opt/req-base.txt \
    && grep '^torch' /opt/requirements-verifier.txt > /opt/req-torch.txt \
    && /opt/b3venv/bin/pip install --no-cache-dir ${PIP_MIRROR:+--index-url $PIP_MIRROR} -r /opt/req-base.txt \
    && /opt/b3venv/bin/pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu -r /opt/req-torch.txt \
    && /opt/b3venv/bin/pip install --no-cache-dir ${PIP_MIRROR:+--index-url $PIP_MIRROR} \
       $(sed 's/+cpu//' /opt/req-torch.txt | tr '\n' ' ')
COPY docker/fetch_models.py /opt/fetch_models.py
RUN HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_XET=1 /opt/b3venv/bin/python /opt/fetch_models.py
# Frozen evaluator (paths already rewritten to /opt/b3bench by the exporter).
COPY momobench/eval_env/ /opt/b3bench/eval_env/
RUN ln -s /opt/blender /opt/b3bench/eval_env/blender-5.0.1-linux-x64 \
    && ln -s /opt/b3venv /opt/b3bench/eval_env/venv \
    && mkdir -p /opt/b3bench/sysroot /opt/b3bench/model_runs /tests/dataset /workspace/exports /logs/verifier
COPY momobench/verify.py /opt/b3bench/verify.py
WORKDIR /workspace
ENTRYPOINT ["python3", "/opt/b3bench/verify.py"]
CMD ["--dataset", "/tests/dataset", "--submission", "/workspace/exports", "--output", "/logs/verifier"]
