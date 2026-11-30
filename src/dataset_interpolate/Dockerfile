FROM python:3.11-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTEST_ADDOPTS="--override-ini=cache_dir=/tmp/dataset-interpolate-home/.pytest_cache" \
    MPLBACKEND=Agg \
    HOME=/tmp/dataset-interpolate-home
WORKDIR /opt/dataset_interpolate
RUN mkdir -p "$HOME" && chmod 1777 "$HOME"
CMD ["bash"]

FROM base AS cpu
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -c "import torch; assert torch.version.cuda is None"
COPY . .
RUN python -m pip install --no-cache-dir '.[test]' && dataset-interpolate --version

FROM base AS cuda
# The cu128 wheel installs the user-space CUDA libraries; Docker supplies the host NVIDIA driver.
RUN python -m pip install --no-cache-dir --timeout 120 'pip>=25.2' \
    && python -m pip install --no-cache-dir --timeout 120 --resume-retries 5 \
        torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
    && python -c "import torch; assert torch.version.cuda == '12.8'"
COPY . .
RUN python -m pip install --no-cache-dir '.[test]' && dataset-interpolate --version
