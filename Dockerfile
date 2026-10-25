# NVIDIA CUDA: Ampere (RTX 30xx) / Ada Lovelace (RTX 40xx)
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

# apt 설치 중 시간대 입력 방지
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Seoul

# 기본 개발 도구와 pose 시각화에 필요한 라이브러리 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    wget \
    bzip2 \
    curl \
    git \
    build-essential \
    ninja-build \
    cmake \
    libglib2.0-0 \
    libgl1 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libxft2 \
    fonts-dejavu-core \
    xauth \
    ffmpeg \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Miniconda 설치 (학습용 Linux x86_64 이미지)
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

# conda-forge 사용: 기본 채널의 대화형 약관 동의 없이 빌드
RUN conda create -n posture-estimator --override-channels -c conda-forge \
    python=3.11 pip tk -y && \
    conda clean --all -y

# bash뿐 아니라 docker run ... python 명령에도 같은 환경 적용
ENV CONDA_DEFAULT_ENV=posture-estimator
ENV PATH=/opt/conda/envs/posture-estimator/bin:/opt/conda/bin:$PATH
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# CUDA 12.8 빌드의 PyTorch 설치 (RTX 4060 / Ada 및 Ampere 지원)
RUN python -m pip install --no-cache-dir \
    torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# 프로젝트 의존성 설치
WORKDIR /posture_estimator
COPY src/posture_estimator/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

# 자체 구현 패키지 설치; 실행 시 같은 경로에 호스트 소스를 연결
COPY src/posture_estimator/ ./
RUN python -m pip install --no-cache-dir -e '.[test]'

# GPU 없이 빌드할 때도 CUDA wheel과 TkAgg 의존성 설치 여부 확인
RUN python -c "import torch, tkinter; from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg; assert torch.version.cuda == '12.8'; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Tk:', tkinter.TkVersion)"

# 호스트 UID/GID로 실행해도 캐시와 Matplotlib 설정을 쓸 수 있는 HOME
ENV HOME=/tmp/posture-estimator-home
RUN mkdir -p "$HOME" && chmod 1777 "$HOME"

CMD ["bash"]
