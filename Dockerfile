# NVIDIA CUDA: Ampere (RTX 30xx) / Ada Lovelace (RTX 40xx)
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Seoul
ENV LANG=C.UTF-8

# 기존 학습·시각화 도구와 Humble의 시스템 Python 3.10
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git build-essential ninja-build cmake \
    python3-venv python3-tk \
    libglib2.0-0 libgl1 libgl1-mesa-dri libglx-mesa0 \
    libx11-6 libxext6 libxrender1 libxft2 fonts-dejavu-core xauth ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ROS 공식 Jammy 패키지 저장소 및 서명 키
ARG ROS_APT_SOURCE_VERSION=1.1.0
RUN curl -fsSL --retry 3 -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb" && \
    dpkg -i /tmp/ros2-apt-source.deb && rm /tmp/ros2-apt-source.deb && \
    apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-ros-base ros-humble-rosbag2 ros-humble-rosbag2-storage-default-plugins \
    ros-humble-rosbag2-storage-mcap ros-humble-rviz2 ros-humble-rviz-default-plugins \
    ros-humble-sensor-msgs ros-humble-geometry-msgs ros-humble-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*

# rclpy와 PyTorch가 같은 인터프리터를 사용한다.
RUN /usr/bin/python3 -m venv --system-site-packages /opt/posture-venv
ENV PATH=/opt/posture-venv/bin:${PATH}
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

WORKDIR /posture_estimator
COPY src/posture_estimator/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir 'numpy>=1.24,<2' scipy -r requirements.txt

# 실시간 추론에서 공유하는 IMU 보간 코드. /posture_estimator 호스트 마운트 밖에 둔다.
COPY src/dataset_forming/dataset_forming/ /opt/posture-libs/dataset_forming/
ENV PYTHONPATH=/opt/posture-libs
COPY src/posture_estimator/ ./
RUN python -m pip install --no-cache-dir -e '.[test]'

# GPU·디스플레이 없이도 빌드 중 ROS/PyTorch ABI와 실행 진입점을 검사한다.
RUN . /opt/ros/humble/setup.sh && \
    python -c "import torch, tkinter, rclpy; from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg; from posture_estimator.real_time import node, rviz; assert torch.version.cuda == '12.8'" && \
    ros2 bag play --help >/dev/null && command -v rviz2 >/dev/null && \
    ros2 pkg prefix rviz_default_plugins >/dev/null

ENV HOME=/tmp/posture-estimator-home
RUN mkdir -p "$HOME" && chmod 1777 "$HOME" && \
    echo 'source /opt/ros/humble/setup.bash' >> /etc/bash.bashrc

# docker.sh -- COMMAND 및 추가 터미널(docker exec -it ... bash) 모두 ROS 환경 사용
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "bash", "-c", "source /opt/ros/humble/setup.bash && exec \"$@\"", "--"]
CMD ["bash"]
