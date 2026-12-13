# 4개 IMU 토픽으로 자세 추론하기

`ros2 bag play`로 bag을 재생하거나 실제 센서를 연결하면 노드가 4개의 `sensor_msgs/msg/Imu`를 구독해 메모리에서 추론한다. 필요한 파일은 학습된 체크포인트와 [real_time.json](../../config/real_time.json)이다. Mocap 토픽이나 NPZ 파일 없이 동작한다.

## 실행 환경 준비

아래는 **Ubuntu 22.04 / ROS 2 Humble 호스트** 기준이다. 학습 Docker는 Python 3.11 conda 환경이고 ROS가 없다. 실시간 노드는 Humble의 `rclpy`를 읽을 수 있는 시스템 Python 3.10으로 실행한다. 패키지 소스를 직접 사용하므로 colcon 빌드는 필요 없다.

PyTorch가 있는 ROS 환경이라면 다음 설치를 건너뛰어도 된다. 처음 환경을 만들 때는 다음을 실행한다.

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 -m venv --system-site-packages ~/.venvs/posture-ros
source ~/.venvs/posture-ros/bin/activate
python -m pip install 'numpy>=1.24,<2' scipy tqdm
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

CPU 전용 PC에서는 마지막 명령의 인덱스를 `https://download.pytorch.org/whl/cpu`로 바꾼다. ROS와 가상환경을 활성화한 터미널에서는 `python -c "import torch, rclpy, scipy; print(torch.__version__, torch.cuda.is_available())"`로 환경을 확인할 수 있다.

## Bag 재생과 추론

**터미널 1**에서 `soccer_ws` 루트로 이동한다. `config/real_time.json`의 `checkpoint`를 현재 모델로 학습한 `best.pt` 또는 `last.pt`로 지정한다. 상대 경로의 기준은 JSON 파일이 있는 디렉터리다. 기본값은 `src/posture_estimator/runs/baseline/best.pt`를 가리킨다.

```bash
source /opt/ros/humble/setup.bash
source ~/.venvs/posture-ros/bin/activate
export PYTHONPATH="$PWD/src/posture_estimator:$PWD/src/dataset_forming${PYTHONPATH:+:$PYTHONPATH}"
python -m posture_estimator.real_time.node --config src/posture_estimator/config/real_time.json
```

`Listening for ...`가 출력되면 **터미널 2**에서 bag을 재생한다. 실제 센서를 쓰는 경우에는 같은 토픽을 발행하는 드라이버를 실행한다.

```bash
source /opt/ros/humble/setup.bash
ros2 bag play /path/to/rosbag2_..._humble
```

**터미널 3**에서 결과를 확인한다. 세 터미널은 같은 ROS 도메인을 사용한다.

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /posture_estimator/pose
# Ctrl+C 후 현재 프레임의 trunk, balance, energy 확인
ros2 topic echo /posture_estimator/heads --once
```

## RViz에서 추정과 GT 비교

`soccer_ws` 루트에서 RViz를 열면 **주황색 추정 스켈레톤**, mocap이 있는 경우 **파란색 GT 스켈레톤**이 함께 표시된다. 점은 분절 원점이고 선은 Pelvis–Trunk, 허벅지–정강이 등 분절 사이의 연결이다.

```bash
source /opt/ros/humble/setup.bash
rviz2 -d src/posture_estimator/posture_estimator/real_time/posture.rviz
```

| `real_time.json`의 `rviz_mode` | 동작 |
|---|---|
| `"auto"` (기본) | 추정값을 즉시 그리고, 같은 시각의 mocap이 있으면 겹쳐 그린다. IMU만 있는 bag도 그대로 사용할 수 있다. |
| `"prediction_only"` | 추정 점·엣지만 표시한다. Mocap을 구독하지 않는다. |
| `"off"` | pose·heads 토픽만 발행한다. |

GT는 비교 표시 전용이다. 네트워크 실행에는 IMU 4개만 사용한다. 노드는 ROS 그래프에서 `geometry_msgs/msg/PoseStamped`인 `Body0/Body1_static/dynamic` 계열의 분절 토픽을 찾아 한 그룹을 선택한다. 표시할 분절 수가 많은 그룹을 우선하고 동률이면 dynamic을 우선한다. 여러 사람이 있을 때는 `"gt_group": "/vrpn_mocap/Body1_dynamic"`처럼 착용자에 맞는 그룹을 지정한다.

GT 위치는 체크포인트의 mocap 단위에서 m로 바꾸고, 해당 프레임의 골반과 양 허벅지로 학습 때와 같은 원점·방향에 맞춘다. 마지막 추정 프레임 시각에서 `gt_tolerance_seconds`(기본 ±0.04초) 안에 있는 분절만 사용한다. 빠진 분절과 그에 연결된 선은 숨긴다. 골반·양 허벅지 중 하나라도 유효하지 않으면 해당 프레임은 추정만 표시한다. 뒤늦게 도착한 GT도 현재 표시 중인 프레임 시각에 맞으면 추가된다.

RViz 설정의 Fixed Frame은 `posture_pelvis_yaw_normalized`, MarkerArray 토픽은 `/posture_estimator/skeletons`다. `markers_topic`을 바꿨다면 RViz의 **Predicted and mocap skeletons → Topic**도 같이 바꾼다.

## 입력과 추론 주기

| 설정 | 기본값과 의미 |
|---|---|
| `imu_topics` | LThigh → `/ebimu/imu_1/data`, RThigh → `imu_2`, LShank → `imu_3`, RShank → `imu_4`. 각 키에 실제 부착 위치의 토픽을 지정한다. 입력 열 순서는 체크포인트를 따른다. |
| `stride_frames` | 기본 5. 50 Hz 학습 모델이면 5프레임마다 한 번, 초당 최대 10개의 추론 윈도우를 만든다. 1이면 프레임마다 추론한다. |
| `timestamp_source` | 기본 `header`. 센서 간에 동기화된 `header.stamp`를 사용한다. `receipt`는 콜백 수신 시점의 ROS 시계를 사용한다. |
| `max_gap_seconds` | 기본 0.1초. 더 긴 센서 공백을 건너 보간하지 않는다. |
| `ignore_imu_covariance` | 기본 `true`로 기존 데이터 변환기의 기본값과 같다. `false`이면 필요한 성분의 covariance 첫 값이 −1인 샘플을 결측으로 처리한다. |
| `device` | `auto`는 CUDA가 보이면 GPU, 그 밖에는 CPU를 선택한다. |
| `pose_topic`, `heads_topic` | 아래 두 출력의 발행 경로를 지정한다. |

**시간 기준.** bag의 원래 기록 시각(`recorded`)은 표준 IMU 메시지에 포함되지 않는다. header가 0이거나 센서끼리 시계를 공유하지 않는 bag은 `timestamp_source`를 `receipt`로 바꾸고, 터미널 1의 노드 명령 뒤에 `--ros-args -p use_sim_time:=true`를 붙인 뒤 터미널 2에서 `ros2 bag play /path/to/bag --clock 200`으로 재생한다. 이 모드의 시각은 재생 중 받은 `/clock`의 근사값이다. 오프라인 변환기가 쓰는 bag 기록 시각 또는 mocap까지 포함한 정렬 시작점과 차이가 있으면 입력 윈도우 경계도 달라질 수 있다.

**윈도우.** 체크포인트에서 샘플링 주파수, 프레임 수, 가속도 배율, IMU 시각 오프셋과 orientation 모드를 읽는다. 가속도·각속도는 센서 로컬 성분을 선형 보간한다. `none`은 orientation 메시지 필드를 읽지 않고 24열을 구성한다. `no_yaw`는 quaternion을 SLERP 보간한 뒤 roll·pitch만 사용해 32열을 구성한다. 50 Hz, 50프레임 모델이라면 약 1초가 지나야 첫 결과가 나온다. 결측으로 윈도우가 끊기거나 bag 시간이 역행하면 연속 프레임을 다시 모은다.

**지연.** BiLSTM에 지금까지 모인 윈도우 전체를 넣고 마지막 프레임의 pose·trunk를 발행한다. Balance·energy는 같은 윈도우 전체의 추정치다. 추론보다 입력이 빠를 때는 실행 중인 추론을 마친 뒤 가장 최근의 대기 윈도우를 처리한다. 따라서 실제 출력 주파수는 장비와 bag 재생 속도에 따라 달라진다.

## 출력 토픽

| 기본 토픽 | 타입 | 데이터 |
|---|---|---|
| `/posture_estimator/pose` | `geometry_msgs/msg/PoseArray` | 마지막 프레임의 분절별 위치(m)와 방향(quaternion xyzw). `header.stamp`는 정렬된 마지막 프레임 시각. |
| `/posture_estimator/heads` | `std_msgs/msg/String` (JSON) | 같은 시각의 `stamp_ns`, 윈도우 첫 시각 `window_start_ns`, pose 배열 순서 `segment_names`, 몸통 높이 `trunk_height_m`, 몸통 좌표계 속도 `trunk_velocity_body_mps` [vx, vy, vz], `balance`, 세 클래스별 `balance_probabilities`, `energy` (0~100). |

Pose의 `frame_id`는 `posture_pelvis_yaw_normalized`다. 학습 표적과 같이 골반을 원점에 놓고 신체 진행 방향을 +X, 왼쪽을 +Y, 위쪽을 +Z로 둔다. Trunk 높이는 지면 기준(m)이다. Pose와 heads를 함께 저장하거나 분석할 때는 `header.stamp`와 `stamp_ns`를 맞춘다.

## 검증

터미널 1과 같은 `PYTHONPATH`에서 다음 명령을 실행한다. 입력 윈도우를 오프라인 변환기와 비교하고 GT의 시간·좌표 정렬과 분절 누락을 검사한다. ROS 통합 테스트는 소형 체크포인트를 읽고 IMU 메시지를 발행한 뒤 pose·heads를 직접 추론한 값과 대조한다. 이후 GT를 발행해 스켈레톤 엣지가 추가되는지도 확인한다.

```bash
python -m unittest posture_estimator.real_time.test_stream posture_estimator.real_time.test_ground_truth posture_estimator.real_time.test_node -v
```
