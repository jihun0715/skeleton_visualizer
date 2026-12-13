# soccer_ws ROS 2 visualization workspace

NOKOV 모션 캡처 skeleton과 EBIMU 센서 값을 각각 RViz2와 `rqt_plot`으로
확인하는 ROS 2 workspace입니다.

`skeleton_visualizer`는 여러 `geometry_msgs/msg/PoseStamped` 토픽을 받아
설정된 뼈 연결을 `visualization_msgs/msg/MarkerArray`로 만들고,
`imu_visualizer`는 EBIMU 원본 토픽을 단일 rqt GUI의 물리량별 탭으로 엽니다.
두 package 모두 시각화 전용이며 IMU 융합, 자세 추론이나 원본 데이터 변경은
수행하지 않습니다.

- skeleton 상세 문서: [`src/skeleton_visualizer/README.md`](src/skeleton_visualizer/README.md)
- IMU 상세 문서: [`src/imu_visualizer/README.md`](src/imu_visualizer/README.md)
- bag 스켈레톤 연속성 일괄 분석: [`src/skeleton_analyzer/README.md`](src/skeleton_analyzer/README.md)
- IMU 4개 → mocap 학습 데이터셋: [`src/dataset_forming/README.md`](src/dataset_forming/README.md)
- IMU 4개 → posture 학습·평가·GT 비교: [`src/posture_estimator/README.md`](src/posture_estimator/README.md)
- IMU 9개로 모캡 결측을 복원하려면 [dataset_interpolate Docker 실행 안내](src/dataset_interpolate/README.md#docker로-시작하기)를 참고합니다.
- 구현 계획: [`docs/skeleton_visualizer_plan.md`](docs/skeleton_visualizer_plan.md),
  [`docs/imu_visualizer_plan.md`](docs/imu_visualizer_plan.md)
- 라이선스: [MIT](LICENSE)

## 핵심 동작

Posture 모델의 Docker 환경은 workspace 최상위 `Dockerfile`로 만듭니다.
`./scripts/posture_estimator/docker_build.sh` 이후 `./scripts/posture_estimator/docker.sh --dataset /path/to/dataset`을
실행하면 `/posture_estimator`에서 학습하고 `/dataset`의 NPZ를 읽습니다.
학습은 [`config/train.json`](src/posture_estimator/config/train.json), 테스트는
[`config/test.json`](src/posture_estimator/config/test.json)을 수정한 뒤 컨테이너 안에서
`python -m posture_estimator.train`, `python -m posture_estimator.test`로 실행합니다.
설정 파일 내부의 상대 경로는 해당 파일이 있는 디렉터리를 기준으로 해석합니다.
GT/예측 GUI 비교에는 컨테이너 실행 시 `--gui`, 테스트 설정에서 `"visualize": true`를 사용합니다.
구체적인 학습·테스트 명령과 데이터 계약은 위 posture_estimator 문서에 있습니다.
같은 이미지에서 [실시간 추론·bag 재생·RViz](src/posture_estimator/posture_estimator/real_time/README.md)도 실행합니다.
학습·NPZ 평가는 ROS 없이 실행할 수 있으며 패키지는 colcon 빌드에서 제외됩니다.

학습 데이터셋을 만들려면 `./scripts/form_dataset.sh /path/to/Soccer_Mocap`을 실행합니다.
기본 출력은 `dataset/`의 50Hz·1초 NPZ이며, IMU 1/2/3/4와 자동 선택한 mocap 그룹을
사용합니다. 입력 루트부터 bag 폴더까지의 구조를 `dataset/` 아래에 그대로 만들어 저장합니다.
시작점을 한 프레임씩 옮겨 끝까지 검사하고 유효한 window를 모두 저장합니다.
Python 환경에 `numpy`, `rosbags`가 필요하며 ROS 재생이나 colcon 빌드는
필요 없습니다. 설치·calibration 설정·배열 계약은 위 dataset_forming 문서를 참고하세요.

데이터 흐름은 다음과 같습니다.

```text
NOKOV PoseStamped topics
  -> latest-pose cache
  -> input position unit -> meter 변환
  -> exact-stamp TF 변환
  -> skeleton MarkerArray
  -> RViz2
```

기본 출력 토픽은 `/skeleton_visualizer/markers`입니다. 입력 토픽, 스켈레톤 edge, 단위, target frame, 렌더링과 QoS는 Python 코드가 아니라 YAML에서 지정합니다.

기본 설정은 다음을 가정합니다.

- 입력 위치 단위: `millimeter`
- 출력·RViz fixed frame: `world`
- 입력 pose frame: NOKOV 프로파일은 `world`로 강제하고 사용자 프로파일은 override가 없을 때 `header.frame_id` 사용
- 위치 변환: `p_m = p_mm * 0.001`
- `world -> mocap_origin`: 이동 0 m, 회전 0 rad인 정적 identity transform
- live clock: system time, `use_sim_time: false`
- bag clock: `/clock`, `use_sim_time: true`

이 값들은 현장 측정 전제입니다. 특히 0인 정적 transform은 두 frame의 원점과 축이 같다고 **가정해서 TF 경로를 만드는 것**이며, 좌표계 캘리브레이션이나 mm→m 변환을 수행하지 않습니다.

## 디렉터리 구조

```text
soccer_ws/
├── docs/
│   ├── skeleton_visualizer_plan.md
│   └── imu_visualizer_plan.md
├── scripts/
│   ├── build.sh
│   ├── convert_bags_to_humble.sh
│   ├── start_skeleton_visualizer.sh
│   └── start_imu_visualizer.sh
└── src/
    ├── skeleton_visualizer/
    │   ├── config/
    │   ├── launch/
    │   ├── rviz/
    │   └── skeleton_visualizer/
    └── imu_visualizer/
        ├── config/
        ├── launch/
        └── imu_visualizer/
```

## 요구 환경

실행과 전체 검증은 ROS 2가 설치된 Ubuntu NUC를 기준으로 합니다. 먼저 NUC에 설치된 실제 ROS 2 배포판을 확인하십시오.

```bash
printenv ROS_DISTRO
ros2 --help
colcon --help
```

필요한 주요 ROS package는 다음과 같습니다.

- `rclpy`, `geometry_msgs`, `visualization_msgs`, `sensor_msgs`
- `tf2_ros`, `tf2_ros_py`
- `launch`, `launch_ros`, `ament_index_python`
- `ros2bag`, `rosbag2_interfaces`, `rosgraph_msgs`, `rviz2`
- `rqt_gui`, `rqt_gui_py`, `rqt_plot`, `python_qt_binding`, `python3-pyqtgraph`
- `python3-yaml`, `colcon`

시스템 ROS 환경을 source한 다음 dependency를 설치합니다. 아래 `humble`은 예시이며 NUC에 설치된 배포판 이름으로 바꾸십시오.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
rosdep install --from-paths src --ignore-src -r -y
```

`build.sh`는 dependency를 설치하거나 기존 `build/`, `install/`, `log/`를 삭제하지 않습니다.

## 빠른 시작: skeleton live 토픽

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
./scripts/build.sh
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --profile body0_dynamic \
  --rviz true
```

스크립트는 자신의 위치에서 workspace root를 찾으므로 다른 디렉터리에서 절대 경로로 실행해도 됩니다. 단, 시스템 ROS 환경은 먼저 source되어 `ROS_DISTRO`와 `colcon` 또는 `ros2`가 보여야 합니다.

`body0_static` 토픽을 보려면 profile만 바꿉니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --profile body0_static \
  --rviz true
```

여기서 `body0_static`은 NOKOV 토픽 이름의 profile입니다. ROS의 `/tf_static`을 의미하지 않습니다.

## 빠른 시작: IMU live 토픽

기본 profile은 `/ebimu/imu_0`부터 `/ebimu/imu_8`까지의 data, mag, battery를
단일 rqt GUI에서 비교합니다. GUI 내부에는 물리량별 탭이 있고, 상단 체크박스로
표시할 IMU를 선택합니다.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
./scripts/build.sh
./scripts/start_imu_visualizer.sh
```

사용할 IMU 번호와 plot 그룹, live/bag 실행법은
[IMU package 문서](src/imu_visualizer/README.md)를 참고하십시오.

## rosbag 재생

### Jazzy bag을 Humble용으로 일괄 변환

`scripts/convert_bags_to_humble.sh`는 원본 옆에 `<bag이름>_humble` 복사본을 만듭니다.
변환할 PC에서 처음 한 번 전용 Python 환경에 도구를 설치합니다.
Ubuntu에서 venv 생성이 안 되면 `python3-venv` 패키지를 먼저 설치하세요.

```bash
./scripts/convert_bags_to_humble.sh --install
```

설치 경로는 `~/.venvs/rosbag-convert`입니다. `--install`은 설치/업데이트만 수행하며
변환은 시작하지 않습니다. 일반 실행에서는 패키지를 자동 설치하지 않습니다.
다른 venv를 쓰려면 `ROSBAG_CONVERT_VENV` 환경변수로 지정합니다.

```bash
# 변환 대상만 확인 (설치/변환 없음)
./scripts/convert_bags_to_humble.sh --dry-run "$HOME/Documents/soccer_proj/Soccer_Mocap"

# 상위 경로 아래의 모든 bag 변환
./scripts/convert_bags_to_humble.sh "$HOME/Documents/soccer_proj/Soccer_Mocap"

# bag 하나만 변환하는 것도 가능
./scripts/convert_bags_to_humble.sh \
  "$HOME/Documents/soccer_proj/Soccer_Mocap/accel-decel/10/rosbag2_2026_10_23-10_09_36"
```

경로를 생략하면 `~/Documents/soccer_proj/Soccer_Mocap`을 사용합니다.
변환 옵션은 `--dst-storage sqlite3 --dst-version 8 --dst-typestore copy`이며,
메시지 타입 정의를 유지하면서 Humble에서 읽을 수 있는 metadata/QoS 형식으로 저장합니다.
`copy`는 메시지 정의 자체를 Humble 타입으로 바꾸는 옵션은 아닙니다.
옵션은 [rosbags 공식 변환 도구](https://github.com/ternaris/rosbags/blob/master/src/rosbags/convert/cli.py)를 참고하세요.

원본은 수정하지 않고, `*_humble` 아래는 검색에서 제외합니다. 기존 출력은 덮어쓰지 않고
형식과 메시지 수를 확인한 후 건너뜁니다. 새 출력도 원본과 전체/토픽·타입별 메시지 수를
비교합니다. 이 검증은 메타데이터 기준이며 메시지 내용의 바이트 단위 검사는 아닙니다.
불완전한 출력은 표시만 하고 삭제하지 않습니다. 변환/검증 실패가 있어도 다음 bag을
계속 처리하고, 마지막에 결과 요약과 종료 코드 1을 반환합니다.
원본과 별도 복사본을 저장하므로 출력 데이터만큼 추가 디스크 공간이 필요합니다.

실제 Humble 환경에서 `ros2 bag info /path/to/bag_humble`로 읽히는지 확인하고,
visualizer의 `--bag`에는 이 `_humble` 경로를 지정하세요.

### 외부 재생 방식

기본 `config/runtime/bag.yaml`은 `play_from_launch: false`입니다. visualizer와 RViz를 먼저 실행하고 다른 터미널에서 bag을 재생합니다.

터미널 1:

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --profile body0_dynamic \
  --rviz true
```

터미널 2:

```bash
source /opt/ros/humble/setup.bash
ros2 bag info /data/mocap_trial
ros2 bag play /data/mocap_trial --clock
```

bag mode는 첫 `/clock` 메시지를 받을 때까지 렌더링을 기다립니다. `--clock`을 빼면 `use_sim_time: true`인 노드와 RViz의 시간이 진행하지 않습니다. 같은 실행에서 `/clock` publisher는 하나만 두십시오.

### launch가 bag까지 관리하는 방식

`--bag`은 runtime YAML의 `bag.path`를 덮어쓰고 `play_from_launch`를 강제로 활성화합니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --profile body0_dynamic \
  --bag /data/mocap_trial \
  --rviz true
```

이때 launch가 다음 형태의 프로세스를 시작합니다.

```bash
ros2 bag play /data/mocap_trial --clock --rate 1.0
```

`rate`, `loop`, `start_paused`는 선택한 runtime YAML에서 읽습니다. managed bag 프로세스가 정상 종료되면 전체 launch도 종료됩니다. `--bag`은 `--runtime bag`과 함께 사용해야 하며 상대 경로는 start script를 호출한 디렉터리를 기준으로 해석됩니다.

`start_paused: true`로 시작한 managed player는 키보드 입력 대신 ROS service로 재개합니다.

```bash
ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume "{}"
```

## 실행 스크립트

### build.sh

```bash
./scripts/build.sh
```

다음을 검사한 뒤 workspace root에서 `src` 아래에 발견되는 모든 ROS package를
한 번에 빌드합니다.

```bash
colcon build --symlink-install
```

- `ROS_DISTRO`가 설정되어 있는가
- `colcon`을 `PATH`에서 찾을 수 있는가
- workspace의 `src` 디렉터리가 존재하는가

### start_skeleton_visualizer.sh

```text
--runtime live|bag
--profile body0_dynamic|body0_static
--rviz true|false
--graph-config PATH
--runtime-config PATH
--bag PATH
```

기본값은 `live`, `body0_dynamic`, `rviz=true`입니다. `install/setup.bash`가 없으면 자동 빌드하지 않고 `build.sh` 실행을 안내하며 종료합니다.

사용 가능한 인자는 다음 명령으로 확인할 수 있습니다.

```bash
./scripts/start_skeleton_visualizer.sh --help
```

### start_imu_visualizer.sh

```text
--runtime live|bag
--profile all_imus
--profile-config PATH
--runtime-config PATH
--bag PATH
```

기본값은 `live`, `all_imus`입니다. `--bag`은 `--runtime bag`과 함께 사용하며,
지정한 bag은 launch가 직접 재생합니다. 세부 동작과 사용자 profile 예시는
[IMU package 문서](src/imu_visualizer/README.md)를 참고하십시오.

## 설정 파일 교체

graph와 runtime 설정은 독립적입니다.

- graph profile: 입력 토픽, source 역할, edge, 입력 단위, frame, 렌더링, QoS
- runtime profile: live/bag, `use_sim_time`, bag player, 정적 TF 제공자

기본 preset 대신 외부 YAML을 사용하려면 다음과 같이 실행합니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --graph-config /data/config/my_subject.yaml \
  --runtime-config /data/config/my_live.yaml \
  --rviz true
```

명시적인 상대 경로는 start script를 호출한 디렉터리를 기준으로 절대 경로로 바뀝니다. launch를 직접 사용할 때의 상대 경로는 설치된 package share를 기준으로 합니다.

경로에 공백이 있으면 shell에서 하나의 인자로 유지되도록 따옴표를 사용합니다. 예: `--bag "/data/trial bag"`. raw launch에서는 `"bag_path:=/data/trial bag"`처럼 대입 전체를 감쌉니다.

설정은 strict schema로 검증됩니다. 필수 key 누락, 알 수 없는 key, 잘못된 enum, 중복 source/topic/edge, 비활성 source를 가리키는 edge는 시작 전에 오류로 처리됩니다. 자세한 key 설명은 [package README](src/skeleton_visualizer/README.md#설정-참고서)를 참고하십시오.

## frame과 정적 transform

기본 live/bag runtime은 launch가 다음과 같은 정적 TF를 발행하도록 설정되어 있습니다.

```bash
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --roll 0 --pitch 0 --yaw 0 \
  --frame-id world \
  --child-frame-id mocap_origin
```

이 명령은 `/tf_static`에 `world` 부모와 `mocap_origin` 자식의 관계를 알립니다. 다음 경우에는 runtime YAML의 `static_transform.provider`를 바꿔야 합니다.

| provider | 사용 조건 | package launch 동작 |
|---|---|---|
| `launcher` | 다른 곳에서 같은 edge를 제공하지 않음 | 정적 TF node 실행 |
| `bag` | bag에 정확한 `world -> mocap_origin` edge가 기록됨 | 별도 publisher를 실행하지 않음 |
| `external` | 외부 node가 정확한 edge를 제공함 | 별도 publisher를 실행하지 않음 |
| `none` | pose가 이미 target frame이거나 bridge가 불필요함 | 별도 publisher를 실행하지 않음 |

동일한 child frame에 둘 이상의 authority를 두지 마십시오. `/tf_static` 토픽이 존재한다는 사실만으로 충분하지 않고, 필요한 parent-child edge가 실제로 있는지 확인해야 합니다.

```bash
ros2 run tf2_ros tf2_echo world mocap_origin
ros2 topic info -v /tf_static
```

## 단위 변환

현재 두 graph preset은 NOKOV 위치가 millimeter로 들어온다고 설정합니다.

```yaml
input_position_unit: millimeter
```

visualizer는 marker용 위치 복사본에만 `0.001`을 곱합니다. 원본 `PoseStamped`, quaternion, timestamp는 바꾸지 않습니다. 변환 순서는 **입력 단위→meter**, 그 다음 **TF 적용**입니다. TF translation은 항상 meter이고 RPY는 radian입니다.

XINGYING의 VRPN Unit을 meter로 바꿨다면 graph도 `meter`로 바꿔야 합니다. upstream에서 이미 meter인 값을 `millimeter`로 설정하면 skeleton이 1/1000 크기로 보입니다.

## 토픽 개요

| 구분 | 토픽 | 타입 |
|---|---|---|
| 입력 | `/Body0_dynamic_.../pose` 또는 `/Body0_static_.../pose` | `geometry_msgs/msg/PoseStamped` |
| 출력 | `/skeleton_visualizer/markers` | `visualization_msgs/msg/MarkerArray` |
| frame | `/tf`, `/tf_static` | TF message |
| bag clock | `/clock` | `rosgraph_msgs/msg/Clock` |

`body0_dynamic`은 38개 source 중 35개를 활성화하고 34개 edge를 그립니다. `body0_static`은 medial knee/ankle landmark를 포함해 42개 source 중 39개를 활성화하고 38개 edge를 그립니다. 전체 목록은 [입력 토픽 inventory](src/skeleton_visualizer/README.md#입력-토픽-inventory)에 있습니다.

## raw ROS 명령

스크립트 없이 직접 빌드하고 launch할 수도 있습니다.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
colcon build --symlink-install
source install/setup.bash

ros2 launch skeleton_visualizer skeleton_visualizer.launch.py \
  graph_config_file:=config/profiles/body0_dynamic.yaml \
  runtime_config_file:=config/runtime/live.yaml \
  rviz:=true
```

managed bag을 raw launch로 실행하려면 `bag_path`를 추가합니다.

```bash
ros2 launch skeleton_visualizer skeleton_visualizer.launch.py \
  graph_config_file:=config/profiles/body0_dynamic.yaml \
  runtime_config_file:=config/runtime/bag.yaml \
  bag_path:=/data/mocap_trial \
  rviz:=true
```

node만 직접 실행할 때는 config의 절대 경로와 일치하는 `use_sim_time`을 전달해야 합니다. 이 방식은 RViz, static publisher, bag player를 시작하지 않습니다.

```bash
ros2 run skeleton_visualizer skeleton_visualizer --ros-args \
  -p graph_config_file:=/path/to/body0_dynamic.yaml \
  -p runtime_config_file:=/path/to/live.yaml \
  -p use_sim_time:=false
```

## 테스트

ROS 2가 설치된 NUC에서 workspace 전체 package test를 실행합니다.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
./scripts/build.sh
source install/setup.bash
colcon test --event-handlers console_direct+
colcon test-result --verbose
```

shell wrapper만 빠르게 검사하려면 다음을 사용할 수 있습니다.

```bash
bash -n scripts/build.sh
bash -n scripts/start_skeleton_visualizer.sh
bash -n scripts/start_imu_visualizer.sh
python3 -m unittest src/skeleton_visualizer/test/test_scripts.py -v
python3 -m unittest src/imu_visualizer/test/test_scripts.py -v
```

## 현재 검증 경계

개발 Mac은 Apple Silicon macOS이며 ROS 2, `colcon`, `rclpy`, RViz2가 설치되어 있지 않습니다. Mac에서는 다음 항목을 검증했습니다.

- Python의 ROS 비의존 config/cache/time 로직
- IMU profile/runtime 검증, topic/curve 구성과 readiness helper
- YAML 구조와 `package.xml` 정적 검사
- launch 파일 Python 문법과 Python style/docstring 검사
- shell 문법, 인자 검증과 fake command 기반 wrapper test

추가로 arm64 ROS 2 Humble 컨테이너에서 `colcon build`, 전체 `colcon test`, `rviz:=false` live launch의 visualizer와 static TF 기동을 확인했습니다. 해당 ros-base 환경에는 RViz2가 없어 GUI는 실행하지 않았습니다.

headless 종단 간 검사에서는 `frame_id=world`, `position.x=1000`인 synthetic millimeter pose를 발행했고, 출력 node marker가 `points[0].x=1.0` meter인지 확인했습니다.

다음 항목은 실제 NUC와 센서 입력에서 반드시 확인해야 합니다.

- 실제 NOKOV PoseStamped 타입·QoS·rate·frame·timestamp
- live/bag subscription과 `/clock`
- exact-stamp TF lookup과 `world -> mocap_origin`
- MarkerArray 및 RViz2 표시
- rosbag seek, loop, pause와 장시간 메모리 사용량
- IMU 0~8의 실제 토픽 타입과 단일 탭형 rqt GUI의 렌더링 부하

## 빠른 문제 해결

- `ROS_DISTRO is not set`: 설치된 배포판의 setup, 예를 들어 `/opt/ros/humble/setup.bash`를 먼저 source합니다.
- `install/setup.bash is missing`: `./scripts/build.sh`를 실행합니다.
- `colcon` 또는 `ros2`를 찾지 못함: ROS 개발 도구 설치와 system setup source를 확인합니다.
- bag mode가 `/clock`을 기다림: `ros2 bag play ... --clock`인지 확인합니다.
- RViz에 아무것도 없음: 입력 토픽, `header.frame_id`, TF edge, fixed frame과 marker topic을 확인합니다.
- skeleton 크기가 비정상: XINGYING VRPN Unit과 `input_position_unit`이 일치하는지 확인합니다.
- IMU 창이 열리기 전에 종료됨: readiness 오류에 표시된 누락 topic/type과 실제 publisher를 확인합니다.
- 일부 뼈만 없음: endpoint 한쪽이 stale이거나 두 pose timestamp 차이가 `max_endpoint_skew_sec`보다 큰지 확인합니다.
- duplicate publisher 경고: live source와 bag replay를 동시에 발행하지 말고 `/clock` publisher도 하나만 유지합니다.

상세 진단 명령과 설정 예시는 [package README의 문제 해결 절](src/skeleton_visualizer/README.md#문제-해결)을 참고하십시오.

## 라이선스

이 프로젝트는 MIT License로 배포됩니다.
