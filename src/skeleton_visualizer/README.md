# skeleton_visualizer package 사용 설명서

`skeleton_visualizer`는 여러 모캡 `geometry_msgs/msg/PoseStamped`를 설정 기반 스켈레톤으로 조합해 RViz2용 `visualization_msgs/msg/MarkerArray`를 발행하는 ROS 2 Python package입니다.

이 package는 입력 pose를 수정하거나 다시 발행하지 않습니다. 위치 단위 변환과 TF 적용은 시각화 marker를 만들 때만 수행합니다. 스켈레톤 연결은 측정·추론 결과가 아니라 YAML에 선언된 디버깅용 graph입니다.

- workspace 빠른 시작: [`../../README.md`](../../README.md)
- 구현 계획: [`../../docs/skeleton_visualizer_plan.md`](../../docs/skeleton_visualizer_plan.md)
- 토픽 로그 수정 계획: [`../../docs/topic_log_modification_plan.md`](../../docs/topic_log_modification_plan.md)

## 기능 범위

포함하는 기능은 다음과 같습니다.

- profile에 등록된 `PoseStamped` 토픽 구독
- source별 최신 pose cache
- millimeter, centimeter 또는 meter 입력을 meter marker로 변환
- 입력 pose timestamp 기준 TF 조회
- node, bone, label과 선택적 orientation axis marker 생성
- live system time과 bag `/clock` 분리
- 선택적 `world -> mocap_origin` 정적 TF node 실행
- 선택적 RViz2와 managed rosbag player 실행
- stale source와 사라진 marker 정리
- 실행 중 발견된 모든 published topic의 수신 시각 기록
- 정상 종료 시 `logs/topic_log.png` 생성

포함하지 않는 기능은 다음과 같습니다.

- IMU payload 분석·융합과 body posture 추론
- pose 또는 TF 보정값 자동 추정
- 센서 시간 동기화 GT 생성
- rosbag 녹화와 데이터셋 저장
- 해부학적 joint center 계산
- trail, mesh 또는 별도 GUI

## 요구 사항

package는 Python 3.10 이상과 ROS 2 환경을 요구합니다. 주요 runtime dependency는 `package.xml`에 선언되어 있습니다.

```text
rclpy
geometry_msgs
visualization_msgs
tf2_ros
tf2_ros_py
launch / launch_ros
ament_index_python
rosgraph_msgs
rosidl_runtime_py
sensor_msgs / std_msgs
tf2_msgs
rcl_interfaces
rosbag2_interfaces
ros2bag
rviz2
python3-yaml
python3-matplotlib
```

ROS 2가 설치된 Ubuntu NUC에서 다음 순서로 dependency와 package를 준비합니다. `humble`은 예시이므로 실제 설치 배포판에 맞게 바꾸십시오.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
rosdep install --from-paths src --ignore-src -r -y
./scripts/build.sh
source install/setup.bash
```

## 입출력 토픽

### ROS interface

| 방향 | 토픽 | 타입 | 기본 QoS/조건 |
|---|---|---|---|
| 입력 | graph의 각 `sources[].topic` | `geometry_msgs/msg/PoseStamped` | profile 기본값: best effort, volatile, keep last 10 |
| 출력 | `/skeleton_visualizer/markers` | `visualization_msgs/msg/MarkerArray` | reliable, volatile, keep last 1 |
| 입력 | `/tf`, `/tf_static` | TF | source frame과 target frame이 다를 때 사용 |
| 입력 | `/clock` | `rosgraph_msgs/msg/Clock` | bag mode에서만 직접 구독 |
| 로그 입력 | 실행 중 publisher가 발견된 모든 토픽 | ROS graph에 공개된 타입 | best effort, volatile, keep last 1 |

비활성 source에는 subscription을 만들지 않습니다. 출력 marker의 기본 frame은 `world`이며 RViz config도 같은 fixed frame을 사용합니다.

### 입력 토픽 inventory

두 기본 profile의 naming rule은 다음과 같습니다.

- dynamic: `/Body0_dynamic_<이름>/pose`
- static: `/Body0_static_<이름>/pose`

`Head/Neck`은 `<이름>` 내부에 `/`가 있는 `/Body0_dynamic_Head/Neck/pose` 또는 `/Body0_static_Head/Neck/pose`입니다.

두 profile에서 공통으로 활성화되는 35개 이름은 다음과 같습니다.

| 영역 | `<이름>` 목록 |
|---|---|
| 몸통·머리 | `Pelvis`, `Trunk`, `Head/Neck`, `FrontHead`, `RearHead`, `TopHead`, `LASIS`, `RASIS`, `VSacral` |
| 왼팔 | `LShoulder`, `LUpperArm`, `LElbow`, `LForearm`, `LWrist`, `LHand` |
| 오른팔 | `RShoulder`, `RUpperArm`, `RElbow`, `RForearm`, `RWrist`, `RHand` |
| 왼다리 | `LThigh`, `LKnee`, `LShank`, `LAnkle`, `LFoot`, `LToe`, `LHeel` |
| 오른다리 | `RThigh`, `RKnee`, `RShank`, `RAnkle`, `RFoot`, `RToe`, `RHeel` |

`body0_static`에는 다음 4개 calibration landmark가 추가로 활성화됩니다.

```text
/Body0_static_LKneeMedial/pose
/Body0_static_LAnkleMedial/pose
/Body0_static_RKneeMedial/pose
/Body0_static_RAnkleMedial/pose
```

다음 helper source는 두 profile에 기록되어 있지만 의미가 확정되지 않아 기본적으로 비활성화되어 있습니다.

```text
/Body0_dynamic_PelvisWRTLab/pose
/Body0_dynamic_TrunkWRTLab/pose
/Body0_dynamic_ROffset/pose

/Body0_static_PelvisWRTLab/pose
/Body0_static_TrunkWRTLab/pose
/Body0_static_ROffset/pose
```

기본 graph 규모는 다음과 같습니다.

| profile | 전체 source | 활성 source | edge |
|---|---:|---:|---:|
| `body0_dynamic` | 38 | 35 | 34 |
| `body0_static` | 42 | 39 | 38 |

실제 NUC에 보이는 토픽과 타입을 먼저 확인하십시오.

```bash
ros2 topic list -t
ros2 topic info -v /Body0_dynamic_Pelvis/pose
ros2 topic echo --once /Body0_dynamic_Pelvis/pose
ros2 topic hz /Body0_dynamic_Pelvis/pose
```

## 실행 방법

### 권장 wrapper

workspace root에서 다음과 같이 실행합니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --profile body0_dynamic \
  --rviz true
```

지원 인자는 다음과 같습니다.

| 인자 | 값 | 의미 |
|---|---|---|
| `--runtime` | `live`, `bag` | 기본 runtime YAML 선택 |
| `--profile` | `body0_dynamic`, `body0_static` | 기본 graph YAML 선택 |
| `--rviz` | `true`, `false` | RViz2 실행 여부 |
| `--graph-config` | 기존 YAML 경로 | 기본 graph 선택을 덮어씀 |
| `--runtime-config` | 기존 YAML 경로 | 기본 runtime 선택을 덮어씀 |
| `--bag` | 기존 bag 경로 | runtime의 bag path를 덮어쓰고 managed 재생 활성화 |

`--bag`은 `--runtime bag`과 함께 사용해야 합니다. 명시적인 상대 파일 경로와 bag 경로는 wrapper를 호출한 현재 디렉터리를 기준으로 해석됩니다.

공백이 포함된 경로는 `--bag "/data/trial bag"`처럼 따옴표로 감쌉니다. raw launch에 직접 넘길 때는 `"bag_path:=/data/trial bag"`처럼 대입 전체를 하나의 인자로 유지합니다.

wrapper는 별도 옵션 없이 `topic_activity_logger`를 항상 함께 실행하고, 절대 경로 `${WORKSPACE_ROOT}/logs/topic_log.png`를 launch에 전달합니다. 기존 파일은 다음 정상 종료에 교체됩니다.

### raw launch

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
source install/setup.bash

ros2 launch skeleton_visualizer skeleton_visualizer.launch.py \
  graph_config_file:=config/profiles/body0_dynamic.yaml \
  runtime_config_file:=config/runtime/live.yaml \
  topic_log_output:=/path/to/soccer_ws/logs/topic_log.png \
  rviz:=true
```

launch의 graph/runtime 상대 경로는 설치된 `share/skeleton_visualizer`를 기준으로 해석됩니다. 외부 YAML은 절대 경로를 전달하는 것이 명확합니다. `topic_log_output`은 logger에 절대 경로로 전달되며, 상대 경로를 주면 launch 프로세스의 현재 디렉터리 기준으로 절대화됩니다.

### node만 직접 실행

다음 명령은 visualizer node만 실행합니다.

```bash
ros2 run skeleton_visualizer skeleton_visualizer --ros-args \
  -p graph_config_file:=/absolute/path/body0_dynamic.yaml \
  -p runtime_config_file:=/absolute/path/live.yaml \
  -p use_sim_time:=false
```

직접 실행은 topic logger, RViz2, static transform publisher와 bag player를 실행하지 않습니다. frame bridge가 필요하면 별도로 준비해야 합니다.

## 토픽 발행 로그

`start_skeleton_visualizer.sh`로 시작한 launch 세션을 `Ctrl-C`로 정상 종료하거나 managed bag 재생이 끝나면 다음 파일이 생성됩니다.

```text
/path/to/soccer_ws/logs/topic_log.png
```

logger는 ROS graph를 주기적으로 조회해 실행 중 publisher가 하나 이상 발견된 모든 토픽을 타입에 맞게 구독합니다. 모캡 `PoseStamped`뿐 아니라 IMU, TF, ROS event처럼 첨부 목록에 포함된 타입도 같은 방식으로 기록하며, 늦게 등장한 publisher도 최종 그림에 포함합니다.

PNG는 토픽별 1개 행을 가지는 1열 N행 subplot입니다. callback이 메시지를 받은 local monotonic elapsed time에 작은 빨간 점을 찍으며 점 사이를 선으로 연결하지 않습니다. 따라서 점이 빈 구간은 logger callback에 수신된 메시지가 없었다는 뜻입니다.

이 로그는 payload의 정상 여부를 분석하지 않습니다. pose 행의 점이 연속적이어도 좌표가 고정됐거나 NaN일 수 있습니다. 반대로 빈 구간은 upstream 미발행 외에 DDS 전달 손실, QoS 비호환 또는 logger 과부하일 수도 있습니다. 세션 시작 직후의 짧은 공백은 DDS discovery와 subscription matching 시간일 수 있으므로 토픽별 원래 발행 주기와 함께 판독하십시오.

RViz 창만 닫는 것은 전체 launch 종료가 아닐 수 있습니다. 터미널의 `Ctrl-C`로 세션을 종료한 뒤 console의 저장 성공 메시지와 PNG를 확인하십시오. `SIGKILL`, 전원 차단, OS crash에서는 종료 처리를 실행할 수 없어 PNG 생성을 보장하지 않습니다.

## live mode

기본 live runtime은 [`config/runtime/live.yaml`](config/runtime/live.yaml)입니다.

```yaml
schema_version: 1
mode: live
use_sim_time: false

static_transform:
  provider: launcher
  parent_frame: world
  child_frame: mocap_origin
  translation_m: [0.0, 0.0, 0.0]
  rotation_rpy_rad: [0.0, 0.0, 0.0]
```

live mode에서는 monotonic receive time으로 source freshness를 판정합니다. `/clock`을 기다리지 않습니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --profile body0_dynamic \
  --rviz true
```

## bag mode

기본 bag runtime은 [`config/runtime/bag.yaml`](config/runtime/bag.yaml)입니다.

```yaml
schema_version: 1
mode: bag
use_sim_time: true
clock_start_timeout_sec: 5.0

bag:
  play_from_launch: false
  path: ""
  rate: 1.0
  loop: false
  start_paused: false

static_transform:
  provider: launcher
  parent_frame: world
  child_frame: mocap_origin
  translation_m: [0.0, 0.0, 0.0]
  rotation_rpy_rad: [0.0, 0.0, 0.0]
```

bag mode에서는 다음 규칙을 적용합니다.

- `use_sim_time`은 반드시 `true`여야 합니다.
- visualizer, RViz2와 launch가 만든 static publisher에 동일한 `use_sim_time`을 전달합니다.
- 첫 `/clock` 전에는 marker를 렌더링하지 않습니다.
- pause 중 ROS time이 멈추므로 wall time만으로 pose를 stale 처리하지 않습니다.
- seek 또는 loop로 `/clock`이 뒤로 이동하면 cache, TF listener와 marker epoch를 초기화합니다.
- `/clock` publisher가 둘 이상이면 경고합니다.

### 외부 bag player

터미널 1:

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --profile body0_dynamic \
  --rviz true
```

터미널 2:

```bash
ros2 bag play /data/mocap_trial --clock
```

### managed bag player

가장 간단한 방법은 `--bag` override입니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --profile body0_dynamic \
  --bag /data/mocap_trial \
  --rviz true
```

`--bag`은 YAML의 `bag.path`보다 우선하며 `play_from_launch: true` 효과를 냅니다. launch가 실행하는 명령에는 항상 `--clock`과 YAML의 `rate`가 포함됩니다. `loop: true`이면 `--loop`, `start_paused: true`이면 `--start-paused`도 추가됩니다.

`start_paused: true`인 managed player는 launch 프로세스의 표준 입력에 의존하지 않고 다음 service로 재개합니다.

```bash
ros2 service call /rosbag2_player/resume std_srvs/srv/Trigger "{}"
```

또는 runtime YAML 복사본에 직접 절대 경로를 지정할 수 있습니다.

```yaml
bag:
  play_from_launch: true
  path: /data/mocap_trial
  rate: 0.5
  loop: true
  start_paused: false
```

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --runtime-config /data/config/trial_bag.yaml \
  --profile body0_dynamic \
  --rviz true
```

runtime YAML 안의 상대 bag path는 해당 YAML이 있는 디렉터리를 기준으로 해석됩니다.

## 설정 참고서

설정 loader는 schema에 없는 key도 거부합니다. 오타를 조용히 무시하지 않으며 오류 메시지에는 YAML 경로와 `$.key.path`가 포함됩니다.

### graph profile

기본 파일:

- [`config/profiles/body0_dynamic.yaml`](config/profiles/body0_dynamic.yaml)
- [`config/profiles/body0_static.yaml`](config/profiles/body0_static.yaml)

최상위 key는 모두 필수입니다.

| key | 의미 |
|---|---|
| `schema_version` | 현재 `1`만 지원 |
| `profile_name` | marker namespace에 쓰는 profile ID |
| `input_position_unit` | `millimeter`, `centimeter`, `meter` |
| `frames` | target/input frame과 TF lookup 정책 |
| `render` | 주기, freshness, marker 표시와 크기 |
| `qos` | 입력 subscription QoS |
| `sources` | PoseStamped source 목록 |
| `edges` | source ID 두 개로 된 bone 목록 |

#### frames

| key | 기본 preset | 의미 |
|---|---|---|
| `target_frame` | `world` | 모든 marker가 최종적으로 표현될 frame |
| `input_frame_override` | `world` | 입력 메시지의 frame 표기와 무관하게 적용할 모캡 좌표 frame |
| `use_tf_transform` | `true` | source와 target이 다를 때 TF 적용 여부 |
| `transform_timeout_sec` | `0.0` | exact-stamp TF lookup timeout; 현재 구현은 non-blocking `0.0`만 허용 |

입력 frame이 target과 다르고 TF가 없으면 해당 source를 그리지 않습니다. 지정 timestamp의 transform을 찾지 못했을 때 latest TF로 조용히 대체하지 않습니다.

`input_frame_override`가 비어 있으면 메시지의 `header.frame_id`를 사용합니다. 값이
있으면 해당 frame을 우선 적용합니다. 기본 NOKOV 프로파일은 전역 모캡 좌표로
발행되는 pose가 개별 `imu_n_link`로 표기되어 TF에서 탈락하지 않도록 `world`를
강제합니다. 따라서 기본 스켈레톤 경로는 mm를 m로 바꾼 뒤 추가 TF 조회 없이
곧바로 RViz marker를 생성합니다. 다른 좌표계의 pose를 연결할 때만 실제 기준
frame에 맞춰 이 값을 변경하십시오.

기본 `body0_dynamic` 및 `body0_static` 프로파일은 `target_frame: world`,
`input_frame_override: world`, `use_tf_transform: false`를 한 세트로 사용합니다.
bag pose가 이미 `world` 좌표이므로 스켈레톤 생성에 TF 변환을 개입시키지 않습니다.

TF frame 이름은 leading slash와 공백이 없는 상대 frame 이름이어야 합니다. 예를 들어 `world`는 유효하지만 `/world`는 config validation에서 거부됩니다.

#### render

| key | 기본값 | 의미 |
|---|---:|---|
| `publish_rate_hz` | `30.0` | marker 생성 주기 |
| `stale_timeout_sec` | `0.5` | source pose freshness 제한 |
| `max_endpoint_skew_sec` | `0.02` | bone 양 끝 timestamp 허용 차이 |
| `zero_stamp_policy` | `receive_time_with_warning` | zero stamp fallback 또는 `drop` |
| `show_nodes` | `true` | 점 marker 표시 |
| `show_bones` | `true` | edge marker 표시 |
| `show_labels` | `true` | source label 표시 |
| `show_axes` | `false` | 유효 quaternion의 orientation axis 표시 |
| `node_diameter_m` | `0.04` | node 직경, meter |
| `bone_width_m` | `0.015` | bone 선 폭, meter |
| `marker_lifetime_sec` | `0.10` | RViz marker lifetime |

source가 stale이거나 TF 변환에 실패하면 그 source와 연결 edge만 빠집니다. edge 양 끝 timestamp 차이가 `max_endpoint_skew_sec`를 넘을 때도 해당 bone만 생략합니다.

#### qos

지원 값은 다음과 같습니다.

- `reliability`: `best_effort`, `reliable`
- `durability`: `volatile`, `transient_local`
- `history`: `keep_last`, `keep_all`
- `depth`: 1 이상의 정수

NOKOV publisher의 실제 QoS와 호환되지 않으면 토픽이 존재해도 메시지를 받지 못할 수 있습니다. `ros2 topic info -v /Body0_dynamic_Pelvis/pose` 결과와 profile을 맞추십시오.

#### sources와 edges

source 한 개의 형식은 다음과 같습니다.

```yaml
- id: pelvis
  topic: /Body0_dynamic_Pelvis/pose
  label: Pelvis
  role: segment
  enabled: true
```

`role`은 `joint`, `segment`, `landmark`, `helper` 중 하나이며 node 색상에 사용됩니다. 토픽 이름을 분석해 관절 의미를 추론하지 않습니다.

`id`는 소문자로 시작하고 소문자·숫자·underscore만 쓰며, `topic`은 `/`로 시작하는 fully-qualified ROS topic 이름이어야 합니다.

edge는 활성 source ID 두 개를 연결합니다.

```yaml
edges:
  - [pelvis, trunk]
  - [trunk, head_neck]
```

중복 ID, 중복 topic, self edge, 방향만 반대인 중복 edge, 존재하지 않거나 비활성인 source를 가리키는 edge는 거부됩니다.

### runtime profile

| key | 의미 |
|---|---|
| `schema_version` | 현재 `1`만 지원 |
| `mode` | `live` 또는 `bag` |
| `use_sim_time` | live는 `false`, bag은 `true`만 허용 |
| `clock_start_timeout_sec` | 첫 `/clock` 대기 경고 시간; 기본 5초 |
| `bag` | bag mode에서 필수, live에서는 금지 |
| `static_transform` | 정적 frame edge의 제공자와 값 |

`bag.play_from_launch`가 `true`이면 `bag.path`가 존재해야 합니다. `rate`는 0보다 커야 하며 `loop`와 `start_paused`는 boolean입니다.

## `world -> mocap_origin`과 provider

기본 identity bridge 명령은 다음과 같습니다.

```bash
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --roll 0 --pitch 0 --yaw 0 \
  --frame-id world \
  --child-frame-id mocap_origin
```

이 명령의 뜻은 다음과 같습니다.

- `world`가 parent, `mocap_origin`이 child입니다.
- translation은 `[0, 0, 0]` meter입니다.
- roll, pitch, yaw는 `[0, 0, 0]` radian입니다.
- 두 frame의 원점과 축이 같다고 선언합니다.
- RViz fixed frame `world`에서 `mocap_origin` pose를 찾을 TF 경로를 만듭니다.

이 명령은 입력 좌표 숫자를 변환하지 않으며 실제 캘리브레이션을 증명하지 않습니다. 측정된 offset이 있다면 `translation_m`과 `rotation_rpy_rad`를 그 값으로 바꿔야 합니다.

`static_transform.provider`의 의미는 다음과 같습니다.

| provider | 필수 설정 | 실제 제공자 | launch 동작 |
|---|---|---|---|
| `launcher` | parent, child, translation, RPY | 이 package의 static publisher | `tf2_ros/static_transform_publisher` 실행 |
| `bag` | parent, child | rosbag에 기록된 TF | 별도 publisher 없음 |
| `external` | parent, child | 사용자가 실행한 외부 node | 별도 publisher 없음 |
| `none` | parent/child와 변환값 불필요 | bridge 불필요 | 별도 publisher 없음 |

`bag`은 bag 안에 `/tf_static`이 있다는 뜻만으로 선택하면 안 됩니다. 정확히 필요한 `world -> mocap_origin` edge가 기록되어 있어야 합니다. `external`을 사용할 때도 외부 프로세스가 동일 edge를 실제로 발행해야 합니다.

동일한 child frame을 `launcher`, bag과 외부 node가 동시에 발행하면 authority가 충돌합니다. 정확히 하나만 선택하십시오.

```bash
ros2 run tf2_ros tf2_echo world mocap_origin
ros2 topic info -v /tf_static
```

pose의 `header.frame_id`가 이미 `world`이면 보통 `provider: none`으로 두고 static bridge를 만들 필요가 없습니다.

## millimeter -> meter adapter

RViz marker와 TF translation은 meter 단위로 취급합니다. graph profile의 `input_position_unit`은 다음 scale을 선택합니다.

| 입력 설정 | scale |
|---|---:|
| `millimeter` | `0.001` |
| `centimeter` | `0.01` |
| `meter` | `1.0` |

예를 들어 NOKOV pose의 `x=1250`이 millimeter라면 marker의 x는 TF 적용 전에 `1.25 m`가 됩니다.

처리 순서는 다음과 같습니다.

1. 원본 `PoseStamped`를 cache에 그대로 보관합니다.
2. marker용 position 복사본에 단위 scale을 한 번 적용합니다.
3. meter 단위 position에 target-frame TF rotation과 translation을 적용합니다.
4. marker를 `target_frame`으로 발행합니다.

orientation quaternion과 timestamp에는 position scale을 적용하지 않습니다. TF translation도 이미 meter이므로 추가로 `0.001`을 곱하지 않습니다.

XINGYING의 VRPN Unit, axis invert와 offset도 upstream 출력에 영향을 줄 수 있습니다. 현장 설정을 기록하고 동일 변환을 visualizer에서 중복 적용하지 마십시오.

## MarkerArray 표현

기본 출력은 `/skeleton_visualizer/markers`입니다.

- 활성 node: role별 색상을 가진 `SPHERE_LIST`
- 활성 edge: 흰색 `LINE_LIST`
- label: source별 `TEXT_VIEW_FACING`
- 선택적 orientation: source별 X/Y/Z `ARROW`
- namespace: `<profile_name>/nodes`, `/bones`, `/labels`, `/axes`

첫 marker frame과 replay epoch 변경 시 `DELETEALL`을 보내고, 이후 사라진 marker에는 명시적 `DELETE`를 보냅니다. marker lifetime도 함께 사용해 node 비정상 종료 후 ghost marker가 오래 남는 것을 줄입니다.

## 시간과 freshness

live와 bag은 서로 다른 시간 기준을 사용합니다.

| 항목 | live | bag |
|---|---|---|
| `use_sim_time` | `false` | `true` |
| freshness 기준 | monotonic receive time | `/clock` 기준 ROS receive time |
| `/clock` 대기 | 없음 | 첫 메시지 전 렌더 중지 |
| 시간 역행 | 해당 없음 | 새 replay epoch로 초기화 |

bag pause 중에는 `/clock`이 멈추므로 wall time이 흘렀다는 이유만으로 pose가 stale되지 않습니다. seek 또는 loop로 시간이 역행하면 과거 epoch의 pose가 새 frame에 섞이지 않도록 cache와 TF listener를 재생성하고 RViz marker를 지웁니다.

## 문제 해결

### `ROS_DISTRO is not set`

시스템 ROS 환경을 먼저 source합니다.

```bash
source /opt/ros/humble/setup.bash
printenv ROS_DISTRO
```

### `install/setup.bash is missing`

workspace를 빌드하지 않았거나 다른 위치의 script를 실행한 상태입니다.

```bash
cd /path/to/soccer_ws
./scripts/build.sh
```

start script는 누락된 install 공간을 자동 생성하거나 기존 결과를 삭제하지 않습니다.

### 입력 토픽은 있는데 marker가 없다

다음 순서로 확인합니다.

```bash
ros2 node info /skeleton_visualizer
ros2 topic info -v /Body0_dynamic_Pelvis/pose
ros2 topic echo --once /Body0_dynamic_Pelvis/pose
ros2 topic info -v /skeleton_visualizer/markers
```

- 선택한 dynamic/static profile이 실제 topic prefix와 일치하는가
- topic type이 `geometry_msgs/msg/PoseStamped`인가
- publisher QoS와 graph `qos`가 호환되는가
- source가 `enabled: true`인가
- pose가 `stale_timeout_sec` 안에 도착하는가
- position이 finite 값인가
- `header.frame_id`와 timestamp가 유효한가

### RViz에 `Fixed Frame [world] does not exist`가 보인다

```bash
ros2 topic echo --once /Body0_dynamic_Pelvis/pose
ros2 run tf2_ros tf2_echo world mocap_origin
ros2 topic info -v /tf_static
```

pose frame이 `mocap_origin`인데 `world -> mocap_origin` 경로가 없다면 `provider: launcher`를 사용하거나 외부에서 정확한 정적 transform을 발행합니다. pose frame이 다른 이름이면 실제 이름에 맞게 설정해야 합니다.

### 점은 보이지만 크기나 거리가 1000배 다르다

XINGYING이 내보내는 단위와 graph `input_position_unit`이 다릅니다.

- upstream millimeter → `input_position_unit: millimeter`
- upstream meter → `input_position_unit: meter`

정적 TF는 단위 adapter가 아니므로 이 문제를 0 transform으로 해결할 수 없습니다.

### bag mode가 `/clock`을 계속 기다린다

```bash
ros2 topic info -v /clock
ros2 param get /skeleton_visualizer use_sim_time
```

외부 재생이면 `ros2 bag play ... --clock`을 사용합니다. managed 재생이면 bag 경로가 존재하는지와 launch 로그를 확인합니다. live와 외부 player, 여러 bag player를 함께 실행해 `/clock` publisher를 중복시키지 마십시오.

### 일부 bone만 사라진다

bone은 양 끝 source가 모두 유효할 때만 그립니다. 한쪽이 stale, TF 실패 또는 non-finite이면 생략됩니다. 두 endpoint의 effective timestamp 차이가 기본 `0.02 s`보다 커도 해당 edge를 생략합니다.

필요하면 현장 rate를 확인한 뒤 `max_endpoint_skew_sec`를 조정하십시오. 값을 크게 만드는 것은 동기화 정확도를 높이지 않으며 서로 다른 시점의 pose 연결을 허용할 뿐입니다.

### orientation axis가 보이지 않는다

기본값은 `show_axes: false`입니다. `true`로 바꾸더라도 quaternion이 0, NaN 또는 무한대이면 axis만 숨깁니다. node와 bone 위치 표시에는 orientation이 필요하지 않습니다.

### config가 시작 전에 거부된다

오류의 파일 경로와 key를 그대로 확인하십시오.

```text
/path/to/config.yaml:$.frames.target_frame: ...
```

schema는 strict하므로 비슷해 보이는 오타 key도 허용하지 않습니다. YAML boolean은 문자열 `"true"`가 아니라 `true`를 사용하고 숫자에는 `NaN`, `inf`를 쓰지 마십시오.

### duplicate publisher 경고가 나온다

node는 활성 source topic과 `/clock` publisher 수를 주기적으로 검사합니다. live publisher와 bag replay가 같은 PoseStamped topic을 동시에 발행하지 않게 하고 bag player도 하나만 유지하십시오.

## 테스트와 현장 검증

ROS 2 환경의 권장 명령은 다음과 같습니다.

```bash
source /opt/ros/humble/setup.bash
cd /path/to/soccer_ws
./scripts/build.sh
source install/setup.bash
colcon test --packages-select skeleton_visualizer --event-handlers console_direct+
colcon test-result --verbose
```

현재 test는 config schema와 loader, 단위 변환·exact-stamp TF, marker 생성·삭제 lifecycle, runtime mode/provider, cache epoch, live/bag 시간 정책, ROS import·launch smoke, style/docstring 검사와 workspace shell wrapper를 다룹니다.

shell만 검사하려면 다음 명령을 사용할 수 있습니다.

```bash
bash -n scripts/build.sh
bash -n scripts/start_skeleton_visualizer.sh
python3 -m unittest src/skeleton_visualizer/test/test_scripts.py -v
```

### 개발 Mac과 NUC의 검증 경계

개발 Mac은 Apple Silicon macOS이며 ROS 2, `colcon`, `rclpy`, RViz2가 없습니다. 이 환경에서는 Python 비의존 test, YAML/XML/Python/shell 정적 검사와 wrapper test를 수행했습니다.

arm64 ROS 2 Humble 컨테이너에서는 `colcon build`, 전체 `colcon test`, `rviz:=false` live launch의 visualizer와 static TF 기동을 확인했습니다. ros-base 이미지에는 RViz2가 없으므로 실제 렌더링은 NUC에서 확인해야 합니다.

같은 headless 환경에서 `frame_id=world`, `position.x=1000`인 synthetic millimeter PoseStamped를 넣어 node marker의 `points[0].x=1.0` meter 출력도 확인했습니다.

NUC에서 최소한 다음을 확인해야 합니다.

1. 실제 `ROS_DISTRO`, Python과 RMW
2. `rosdep install`과 NUC 환경의 `colcon build`, `colcon test`
3. dynamic/static PoseStamped 목록과 실제 message type
4. publisher QoS, rate, `header.frame_id`, timestamp
5. XINGYING Unit, axis invert와 offset
6. `world -> mocap_origin` TF의 실제 필요성과 방향
7. live RViz 표시와 mm→m 크기
8. 외부/managed bag의 `/clock`, pause, seek와 loop
9. 중복 publisher와 30분 실행 시 메모리 사용량

## 안전한 config 수정 절차

기본 파일을 직접 크게 바꾸기보다 복사본을 만들어 검증하는 방법을 권장합니다.

```bash
cp src/skeleton_visualizer/config/profiles/body0_dynamic.yaml /data/config/subject_a.yaml
```

다음 순서로 작은 변경을 확인합니다.

1. 실제 topic 이름과 `enabled`를 맞춥니다.
2. `input_position_unit`을 upstream Unit과 맞춥니다.
3. pose `header.frame_id`와 target frame 경로를 확인합니다.
4. 최소 pelvis-trunk-head edge로 live 움직임을 봅니다.
5. 팔과 다리 edge를 단계적으로 추가합니다.
6. landmark와 helper 의미가 확인된 뒤 활성화합니다.

```bash
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --graph-config /data/config/subject_a.yaml \
  --rviz true
```

한 source가 보이지 않아도 나머지 skeleton은 계속 표시됩니다. 이것은 시각화의 견고성을 위한 동작이며 누락된 source를 유효한 GT로 간주한다는 뜻은 아닙니다.

## 라이선스

MIT License. workspace root의 [`LICENSE`](../../LICENSE)를 참고하십시오.
