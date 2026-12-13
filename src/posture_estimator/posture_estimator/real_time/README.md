# Docker에서 4개 IMU로 실시간 자세 추론

`posture-estimator:latest` 컨테이너 하나에서 **IMU 추론 노드 → RViz → bag 재생** 순서로 실행한다. 노드는 IMU 토픽 4개를 직접 구독한다. Mocap이 있으면 RViz에서 추정값과 겹쳐 보고, IMU만 있는 bag은 추정값만 본다.

## 1. 호스트에서 이미지와 가중치 준비

Linux 학습 PC에서 Docker, NVIDIA 드라이버, NVIDIA Container Toolkit을 사용한다. RViz를 보려면 X11 또는 XWayland 데스크톱에서 터미널을 연다. ROS 2 Humble, RViz2, PyTorch는 이미지에 포함된다.

`soccer_ws` 루트에서 이미지를 빌드한다. 기존 학습 이미지가 있다면 이번 변경 후 한 번 다시 빌드한다.

```bash
./scripts/posture_estimator/docker_build.sh
```

| 항목 | 호스트 경로 예시 | 컨테이너 안에서 보이는 경로 |
|---|---|---|
| 패키지·코드 | `soccer_ws/src/posture_estimator/` | `/posture_estimator/` (기본 작업 디렉터리) |
| 추론 설정 | `soccer_ws/src/posture_estimator/config/real_time.json` | `/posture_estimator/config/real_time.json` |
| 기본 가중치 | `soccer_ws/src/posture_estimator/runs/baseline/best.pt` | `/posture_estimator/runs/baseline/best.pt` |
| bag 상위 폴더 | `$HOME/Documents/soccer_proj/Soccer_Mocap/` | `/dataset/` (읽기 전용) |

[real_time.json](../../config/real_time.json)의 `checkpoint`에 사용할 가중치를 지정한다. 기본값 `../runs/baseline/best.pt` 등 상대 경로는 **JSON 파일 위치 기준**이다. bag 경로는 재생 명령에서 지정한다.

## 2. 터미널 1 — 컨테이너와 추론 노드 시작

호스트의 `soccer_ws`에서 아래 명령을 실행하고 이 터미널을 열어 둔다. `--dataset`은 실제 bag이 들어 있는 상위 폴더로 바꾼다.

```bash
./scripts/posture_estimator/docker.sh \
  --dataset "$HOME/Documents/soccer_proj/Soccer_Mocap" --gui -- \
  python -m posture_estimator.real_time.node --config config/real_time.json
```

평소처럼 `docker.sh --dataset … --gui`로 **이미 컨테이너 셸에 들어온 경우**에는 그 셸에서 다음 줄만 실행한다.

```bash
python -m posture_estimator.real_time.node --config config/real_time.json
```

`Listening for ...`가 나오면 모델이 준비된 상태다. 나머지 터미널은 `docker exec`로 이 컨테이너에 연결한다. 아래에서 사용하는 `posture-estimator`는 기본 컨테이너 이름이다.

## 3. 터미널 2 — RViz 열기

새 호스트 터미널에서 실행한다.

```bash
docker exec -it posture-estimator bash -c \
  'source /opt/ros/humble/setup.bash && exec rviz2 -d /posture_estimator/posture_estimator/real_time/posture.rviz'
```

프리셋에는 Fixed Frame(`posture_pelvis_yaw_normalized`)과 MarkerArray 토픽(`/posture_estimator/skeletons`)이 설정돼 있다. **주황색은 추정, 파란색은 GT**다. 양쪽 모두 분절 원점을 점으로, Pelvis–Trunk나 허벅지–정강이 같은 연결을 선으로 표시한다.

- **몸통 속도**는 Trunk 원점에서 뻗는 화살표다. 화살표 길이 25 cm가 1 m/s에 해당한다. 주황색 화살표는 모델의 몸통 좌표계 속도를 예측 Trunk 방향으로 회전해 표시한다. 파란색 화살표는 연속된 mocap Trunk의 월드 위치를 시간 미분한 뒤 표시 좌표축에 맞춘 값이다. 정지하면 화살표가 사라진다.
- **몸통 높이**는 Trunk와 바닥 사이의 수직 거리로 읽는다. 주황색 반투명 면은 예측 바닥, 파란 격자는 GT 바닥이다. 골반이 화면의 원점이므로 바닥의 z는 각각 **표시된 Trunk z − 지면 기준 Trunk 높이**다. GT 위치가 한 프레임뿐이어도 바닥은 표시하며, 유효한 이웃 프레임이 생기면 속도 화살표도 표시한다.

## 4. 터미널 3 — bag 재생

새 호스트 터미널에서 실행한다. `/dataset/...` 부분을 실제 Humble 호환 bag 디렉터리로 바꾼다.

```bash
docker exec -it posture-estimator bash -c \
  'source /opt/ros/humble/setup.bash && exec ros2 bag play /dataset/accel-decel/10/rosbag2_2026_10_23-10_09_36_humble'
```

50 Hz·50프레임 모델이면 네 센서의 데이터가 약 1초 쌓인 뒤 첫 자세가 나온다. bag이 끝나도 터미널 1의 노드와 RViz는 계속 실행되므로 터미널 3에서 다른 bag을 재생할 수 있다.

## 설정

| `real_time.json` 항목 | 의미 |
|---|---|
| `imu_topics` | 기본은 LThigh → `/ebimu/imu_1/data`, RThigh → `/ebimu/imu_2/data`, LShank → `/ebimu/imu_3/data`, RShank → `/ebimu/imu_4/data`. 실제 부착 위치에 맞춰 지정한다. |
| `stride_frames` | 기본 5. 50 Hz 모델은 5프레임마다 추론해 초당 최대 10개 결과를 발행한다. 추론이 밀리면 가장 최근 대기 윈도우를 처리한다. |
| `device` | `auto`면 CUDA가 보일 때 GPU, 그 외에는 CPU를 쓴다. |
| `timestamp_source` | 기본 `header`. 네 센서의 동기화된 `header.stamp`로 시간을 맞춘다. `receipt`는 수신 시점의 ROS 시계를 사용한다. |
| `max_gap_seconds`, `ignore_imu_covariance` | 기본 0.1초보다 긴 공백을 건너 보간하지 않는다. covariance 처리 기본값은 데이터 변환기와 같은 `true`. `false`면 필요한 성분의 covariance 첫 값 −1을 결측으로 처리한다. |
| `rviz_mode` | `auto`(기본)는 추정과 가능한 GT를 표시한다. `prediction_only`는 추정 스켈레톤·속도 화살표·바닥만 표시한다. `off`는 마커 발행을 끈다. |
| `gt_group`, `gt_tolerance_seconds` | 기본 그룹은 자동 선택한다. 여러 사람이면 예를 들어 `/vrpn_mocap/Body1_dynamic`을 지정한다. GT 시간 허용 범위는 기본 ±0.04초다. |
| `pose_topic`, `heads_topic`, `markers_topic` | 출력 경로. `markers_topic`을 바꿀 때는 RViz의 **Predicted and mocap skeletons → Topic**도 바꾼다. |

체크포인트에서 센서 순서, 샘플링 주파수, 윈도우 길이, 가속도 배율, 시각 오프셋, orientation 모드를 읽는다. `none`은 센서 로컬 가속도·각속도 24열을 사용한다. `no_yaw`는 quaternion을 SLERP 보간한 후 roll·pitch를 더한 32열을 사용한다. 결측으로 윈도우가 끊기거나 bag 시간이 역행하면 새 윈도우를 모은다.

**header 시각이 0이거나 센서끼리 다른 시계를 쓰는 bag**은 `timestamp_source`를 `receipt`로 바꾼다. 터미널 1의 노드 명령 끝에 `--ros-args -p use_sim_time:=true`, 터미널 3의 `ros2 bag play` 명령 끝에 `--clock 200`을 붙인다. 이때 쓰는 시각은 재생 중 수신한 `/clock` 기준이라 오프라인 변환기의 bag 기록 시각과 차이가 생길 수 있다.

GT 비교는 `geometry_msgs/msg/PoseStamped` 분절 토픽을 사용한다. 자동 선택은 표시 가능한 분절이 많은 그룹, 동률이면 dynamic 그룹을 우선한다. GT 위치를 체크포인트의 mocap 단위에서 m로 바꾸고 골반 원점과 양 허벅지 방향을 추정 포즈와 같은 기준에 맞춘다. 누락된 분절과 엣지는 숨긴다. 같은 시각의 골반·양 허벅지가 없으면 추정만 표시한다. GT는 네트워크 입력에 들어가지 않는다.

## 출력과 확인

| 컨테이너의 기본 토픽 | 타입 | 내용 |
|---|---|---|
| `/posture_estimator/pose` | `geometry_msgs/msg/PoseArray` | 윈도우 마지막 프레임의 분절 위치(m)와 방향(xyzw). 골반 원점, 전방 +X, 좌측 +Y, 위 +Z. |
| `/posture_estimator/heads` | `std_msgs/msg/String` (JSON) | 같은 프레임의 `trunk_height_m`(지면 기준), `trunk_velocity_body_mps` [vx, vy, vz], 윈도우 단위 `balance`·`balance_probabilities`·`energy`(0–100). `segment_names`는 pose 배열 순서, `window_start_ns`는 윈도우 시작 시각이다. `stamp_ns`로 pose의 header 시각과 대응시킨다. |
| `/posture_estimator/skeletons` | `visualization_msgs/msg/MarkerArray` | 분절 점·연결선, Trunk 속도 화살표, 지면. RViz의 Namespaces에서 `prediction/velocity`, `prediction/floor`, `gt/velocity`, `gt/floor`를 각각 켜고 끌 수 있다. |

토픽이나 설치 상태를 확인할 때는 호스트에서 `docker exec -it posture-estimator bash`를 실행한다. **열린 컨테이너 셸**에서는 아래 명령을 직접 쓸 수 있다.

```bash
ros2 topic list
ros2 topic hz /posture_estimator/pose
# Ctrl+C 후
ros2 topic echo /posture_estimator/heads --once
```

소형 체크포인트와 합성 메시지로 입력 정렬, 추론 토픽, GT 엣지 표시를 검사하려면 같은 셸에서 실행한다.

```bash
python -m unittest posture_estimator.real_time.test_stream posture_estimator.real_time.test_ground_truth posture_estimator.real_time.test_node -v
```
