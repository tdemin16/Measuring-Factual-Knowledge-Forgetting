FROM vllm/vllm-openai:v0.23.0-cu129-ubuntu2404

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/fkr/.venv \
    VIRTUAL_ENV=/opt/fkr/.venv \
    PATH="/opt/fkr/.venv/bin:${PATH}"

WORKDIR /workspace/fkr

RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --upgrade uv && \
    (python3 -m pip uninstall -y flash-attn flash_attn || true) && \
    mkdir -p /opt/fkr

COPY pyproject.toml uv.lock README.md ./
RUN python3 -m venv --system-site-packages "${VIRTUAL_ENV}" && \
    uv sync \
        --active \
        --frozen \
        --no-dev \
        --no-install-project \
        --no-install-package vllm \
        --no-install-package torch \
        --no-install-package torchaudio \
        --no-install-package torchvision && \
    "${VIRTUAL_ENV}/bin/python" -c "import torch, vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)"

COPY . ./
RUN uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-deps -e . && \
    "${VIRTUAL_ENV}/bin/python" -c "import torch, vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)"

CMD ["/bin/bash"]
