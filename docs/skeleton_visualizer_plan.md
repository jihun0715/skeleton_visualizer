# 모캡 스켈레톤 시각화 ROS 2 패키지 구현 계획

- 상태: 초기 구현 완료, 실제 NUC·NOKOV·RViz2 현장 검증 대기
- 기준일: 2026-09-03
- 대상 workspace: `Project_Soccer/soccer_ws`
- 패키지명: `skeleton_visualizer`

## 1. 목표와 범위

- 여러 모캡 `geometry_msgs/msg/PoseStamped`를 구독해 RViz2용 `MarkerArray`로 표시한다.
- 각 pose 위치는 node, 설정된 node 쌍은 bone이 된다.
- 입력 토픽, 역할, bone graph, frame, QoS는 YAML에서 지정한다.
- 토픽명이 바뀌어도 코드 수정이나 재빌드 없이 대응한다.
- 현재 모캡 `pose.position`의 단위는 millimeter로 취급한다.
- marker를 만들 때 각 축에 `0.001`을 한 번 곱해 meter로 바꾼다.
- 원본 `PoseStamped`는 수정·재발행하지 않고 orientation은 선택적으로 RGB 축으로 표시한다.
- 화면 결과는 디버깅용 stick skeleton이며 새로운 GT 측정값이 아니다.
- visualizer executable은 `/tf`나 `/tf_static`을 직접 발행하지 않는다.
- launch는 설정에 따라 표준 `static_transform_publisher`를 함께 실행한다.

### 비범위

- IMU 구독, 자세 추론, 센서 융합, GT dataset 생성
- smoothing, 보간, 관절각 계산 또는 시간 동기화 알고리즘
- rosbag 녹화·데이터 변환과 토픽명의 정규식 자동 발견
- 동적 TF 추정과 모캡 좌표계 자동 캘리브레이션

## 2. 입력 해석 원칙

- 첨부 결과에는 dynamic `PoseStamped` 38개와 static 42개가 있다.
- static에는 양쪽 medial knee·ankle 네 항목이 추가된다.
- `/Body0_dynamic_Head/Neck/pose`처럼 이름 중간에 slash가 있다.
- 토픽 문자열을 분해해 ID, 역할 또는 부모 관계를 추론하지 않는다.
- `Pelvis`와 `PelvisWRTLab`, `Trunk`와 `TrunkWRTLab`이 함께 존재한다.
- `WRTLab`, `dynamic`, `static`의 의미는 이름만 보고 확정하지 않는다.
- `LUpperArm`, `LThigh`, `Trunk` 등 segment 원점을 이으면 해부학적 관절 중심과 다를 수 있다.
- source 역할은 `joint`, `segment`, `landmark`, `helper` 중 하나다.
- 의미가 확인되지 않은 helper는 제외하며 edge는 YAML 목록을 그대로 사용한다.
- 첫 graph는 pelvis-trunk-head와 좌우 팔·다리 chain으로 시작한다.
- 실제 동작을 본 뒤 role, helper 포함 여부, edge를 수정한다.
- 첨부만으로는 frame, stamp, rate, QoS와 TF 관계를 확정할 수 없다.
- 현재 첨부에는 `/tf` publisher가 있지만 `/tf_static`은 보이지 않는다.

## 3. 패키지 구조와 책임

~~~text
soccer_ws/
├── scripts/
│   ├── build.sh
│   └── start_skeleton_visualizer.sh
└── src/
    └── skeleton_visualizer/
        ├── {package.xml,setup.py,setup.cfg}
        ├── resource/skeleton_visualizer
        ├── skeleton_visualizer/{node,config_loader,validation,models}.py
        ├── skeleton_visualizer/{pose_cache,time_policy,frame_transformer}.py
        ├── skeleton_visualizer/{marker_builder,marker_lifecycle}.py
        ├── config/profiles/{body0_dynamic,body0_static}.yaml
        ├── config/runtime/{live,bag}.yaml
        ├── launch/skeleton_visualizer.launch.py
        ├── rviz/skeleton_visualizer.rviz
        ├── test/{test_core_config,test_config_loader,test_pose_cache}.py
        ├── test/{test_time_policy,test_frame_transformer,test_marker}.py
        ├── test/{test_ros_imports,test_scripts,test_flake8,test_pep257}.py
        └── README.md
~~~

- 1차 구현은 Python, `rclpy`, `ament_python`을 사용한다.
- node는 ROS 입출력과 timer, loader는 YAML 검증을 담당한다.
- cache는 최신 원본 pose 하나, builder는 단위와 frame이 정리된 marker를 담당한다.
- 핵심 의존성은 `rclpy`, `geometry_msgs`, `visualization_msgs`, `tf2_ros`, `tf2_ros_py`다.
- custom message와 service는 만들지 않는다.

### workspace 실행 스크립트

- 두 스크립트는 ROS package 밖의 `soccer_ws/scripts`에 둔다.
- 두 파일은 `#!/usr/bin/env bash`, `set -euo pipefail`을 사용하고 실행 권한을 부여한다.
- 현재 shell 위치가 아니라 스크립트 자신의 경로로 `soccer_ws` root를 계산한다.
- `build.sh`는 ROS 환경과 `colcon` 존재를 확인한 뒤 workspace root에서 빌드한다.
- 기본 명령은 `colcon build --symlink-install --packages-select skeleton_visualizer`다.
- build script는 `sudo`, dependency 설치 또는 기존 build 산출물 삭제를 수행하지 않는다.
- `start_skeleton_visualizer.sh`는 먼저 `install/setup.bash` 존재를 검사한다.
- 설치 공간이 없으면 자동 빌드하지 않고 `./scripts/build.sh` 실행을 안내하며 종료한다.
- start script는 runtime, profile, RViz 인자를 config 경로와 launch 인자로 변환한다.
- 실제 실행은 `exec ros2 launch skeleton_visualizer skeleton_visualizer.launch.py ...`로 넘긴다.
- bag player나 static TF 실행 로직은 shell에 복제하지 않고 package launch가 담당한다.
- 기본 인터페이스는 `--runtime live|bag --profile body0_dynamic|body0_static --rviz true|false`다.

## 4. 설정 계약

- launch 인자는 `graph_config_file`, `runtime_config_file`, `bag_path`, `rviz`다.
- graph profile은 source, edge, 출력 frame, render, QoS를 정의한다.
- runtime config는 live/bag, ROS clock, bag player, 정적 TF 제공자를 정의한다.
- dynamic과 static은 서로 독립된 완전한 profile로 작성한다.
- config 변경은 노드 재시작으로 반영하며 hot reload는 지원하지 않는다.

### graph profile 예시

~~~yaml
schema_version: 1
profile_name: body0_dynamic
input_position_unit: millimeter

frames:
  target_frame: world
  input_frame_override: mocap_origin
  use_tf_transform: true
  transform_timeout_sec: 0.0

render:
  publish_rate_hz: 30.0
  stale_timeout_sec: 0.5
  max_endpoint_skew_sec: 0.02
  zero_stamp_policy: receive_time_with_warning
  show_nodes: true
  show_bones: true
  show_labels: true
  show_axes: false
  node_diameter_m: 0.04
  bone_width_m: 0.015
  marker_lifetime_sec: 0.10

qos:
  reliability: best_effort
  durability: volatile
  history: keep_last
  depth: 10

sources:
  - {id: pelvis, topic: /Body0_dynamic_Pelvis/pose, label: Pelvis, role: segment, enabled: true}
  - {id: trunk, topic: /Body0_dynamic_Trunk/pose, label: Trunk, role: segment, enabled: true}
  - {id: head_neck, topic: /Body0_dynamic_Head/Neck/pose, label: Head/Neck, role: joint, enabled: true}
  - {id: pelvis_wrt_lab, topic: /Body0_dynamic_PelvisWRTLab/pose, label: PelvisWRTLab, role: helper, enabled: false}

edges:
  - [pelvis, trunk]
  - [trunk, head_neck]
~~~

- 위 role과 edge는 schema 예시이며 현장 검증 전 확정값이 아니다.
- 두 실제 profile에는 사용할 source를 모두 명시한다.
- 현재 기본 단위는 `millimeter`, 목표 frame은 `world`다.
- 실제 입력 `frame_id`를 확인해 `mocap_origin` 가정을 확정한다.

### live runtime 예시

~~~yaml
schema_version: 1
mode: live
use_sim_time: false

static_transform:
  provider: launcher
  parent_frame: world
  child_frame: mocap_origin
  translation_m: [0.0, 0.0, 0.0]
  rotation_rpy_rad: [0.0, 0.0, 0.0]
~~~

### bag runtime 예시

~~~yaml
schema_version: 1
mode: bag
use_sim_time: true
clock_start_timeout_sec: 5.0

bag:
  play_from_launch: true
  path: /data/mocap_trial
  rate: 1.0
  loop: false
  start_paused: false

static_transform:
  provider: launcher
  parent_frame: world
  child_frame: mocap_origin
  translation_m: [0.0, 0.0, 0.0]
  rotation_rpy_rad: [0.0, 0.0, 0.0]
~~~

- `provider`는 `launcher`, `bag`, `external`, `none` 중 하나다.
- `launcher`는 package launch가 발행하고 `external`은 별도 프로세스가 발행한다.
- `bag`은 bag에 정확히 같은 parent-child edge가 기록된 경우에만 쓴다.
- `none`은 두 frame이 같아 bridge가 불필요할 때 쓴다.
- `/tf_static`의 존재가 아니라 `world -> mocap_origin` edge 자체를 확인한다.
- 외부에서 bag을 재생하면 `play_from_launch: false`로 두고 path는 비워도 된다.

### 설정 검증

- `schema_version`, mode, provider와 enum의 지원 여부를 검사한다.
- source ID 형식, 중복 ID, 빈·중복·잘못된 topic을 검사한다.
- edge 양 끝이 활성 source인지 확인하고 self·중복 edge를 거부한다.
- rate, timeout과 marker 크기 범위를 검사한다.
- live/false, bag/true `use_sim_time` 조합을 기본 계약으로 검사한다.
- managed bag은 존재하는 path를 요구한다.
- static parent/child가 비거나 같으면 거부하고 translation m·RPY rad 계약을 검사한다.
- 오류에는 config 경로와 key를 포함하고 subscription 생성 전에 종료한다.

## 5. 구독과 렌더링 흐름

- 흐름은 `PoseStamped → latest cache → mm-to-m → TF → MarkerArray → RViz2`다.
- 활성 source마다 subscription 하나를 만들어 노드 수명 동안 보관한다.
- callback은 최신 원본 메시지와 수신 시각만 갱신한다.
- render timer가 cache snapshot으로 한 화면 프레임을 만든다.
- exact sync로 묶지 않으며 source 하나가 없거나 stale이면 관련 node·edge만 숨긴다.
- 첫 구현은 `SingleThreadedExecutor`를 사용한다.
- live와 bag은 같은 토픽을 구독하고 launch가 동일한 `use_sim_time`을 visualizer와 RViz2에 전달한다.
- 조건부 static publisher에도 같은 ROS parameter를 전달한다.
- managed bag은 `ExecuteProcess`, external bag은 별도 터미널에서 `ros2 bag play ... --clock`을 실행한다.
- 같은 토픽에 live와 replay publisher가 동시에 있으면 명확히 경고한다.

## 6. 단위, frame과 시간 정책

### 위치 단위와 TF 순서

- cache에는 원본 `PoseStamped`를 그대로 둔다.
- finite position의 marker용 복사본에 `p_m = 0.001 × p_mm`를 정확히 한 번 적용한다.
- unit이 `meter`이면 scale 1.0을 사용한다.
- orientation, quaternion, stamp에는 위치 scale을 적용하지 않는다.
- TF translation은 meter이므로 mm-to-m을 먼저 하고 TF를 적용한다.
- source frame과 target frame이 같으면 단위 변환만 한다.
- frame이 다르면 원본 stamp의 TF를 조회하며, 사용 중지·실패 시 source를 제외한다.
- 단일 스레드 callback을 막지 않도록 TF timeout은 0초만 허용하고 누락된 transform은 다음 render tick에서 다시 조회한다.
- 실패한 조회를 latest TF로 조용히 대체하지 않는다.
- 모든 point를 target frame으로 만든 뒤 하나의 `MarkerArray`를 구성한다.

### 입력 frame과 timestamp

- `header.frame_id`를 입력 frame 계약으로 취급한다.
- 빈 frame은 임의로 덮어쓰지 않고 검증된 override가 없으면 source를 제외한다.
- 원본 stamp와 local receive time을 모두 cache한다.
- zero stamp는 설정된 fallback을 적용하고 warning을 throttle한다.
- endpoint stamp 차이가 한계를 넘으면 해당 bone만 제외한다.
- marker는 target frame과 render stamp를 쓰며 최신값 조합을 동기화 GT라고 부르지 않는다.

### live와 bag clock

- live stale 판정은 monotonic receive time을 사용한다.
- bag render·stale 판정은 ROS time을 써서 pause 중 pose가 stale되지 않게 한다.
- bag mode에서는 첫 `/clock` 전까지 render와 stale 판정을 시작하지 않는다.
- timeout 뒤에는 `--clock`과 `use_sim_time` 설정을 안내하는 경고만 낸다.
- `/clock`이 뒤로 이동하면 seek 또는 loop에 의한 새 replay epoch로 본다.
- 새 epoch에서 pose cache와 marker를 지우고 TF buffer/listener도 재생성한다.
- 새 메시지가 오기 전에는 이전 skeleton을 다시 표시하지 않는다.
- bag 재생 중 `/clock` publisher는 하나만 유지한다.

### `world -> mocap_origin` 정적 bridge

~~~bash
ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z 0 \
  --roll 0 --pitch 0 --yaw 0 \
  --frame-id world \
  --child-frame-id mocap_origin
~~~

- 이것은 별도 shell script가 아니라 `tf2_ros`의 표준 executable 실행 명령이다.
- 이동 0 m, 회전 0 rad인 정적 관계를 `/tf_static`에 발행한다.
- RViz fixed frame `world`에서 `mocap_origin` 데이터를 조회할 경로를 만든다.
- identity transform은 두 frame의 원점·축이 같다는 가정이며 단위 adapter가 아니다.
- launch는 `provider: launcher`일 때 config 값으로 이 노드를 실행한다.
- pose frame이 이미 `world`이면 `provider: none`으로 둔다.
- bag/외부 노드가 제공하면 해당 provider를 택해 중복 authority를 금지한다.
- 실제 offset이 확인되면 translation은 meter, RPY는 radian 값으로 교체한다.
- zero transform은 보이게 하는 bridge일 뿐 실제 좌표 캘리브레이션을 증명하지 않는다.

## 7. MarkerArray와 RViz2

- 기본 출력은 `/skeleton_visualizer/markers`다.
- 유효 node는 `SPHERE_LIST`, 유효 edge는 `LINE_LIST` 하나씩으로 묶는다.
- namespace는 `<profile>/nodes`, `<profile>/bones`, ID 0이며 edge마다 두 점을 넣는다.
- role별 색상은 point별 colors로 표현하고 alpha를 검사한다.
- label은 `TEXT_VIEW_FACING`, axis는 X/Y/Z `ARROW`로 만든다.
- label/axis ID는 source 순서로 정하고 같은 ID를 매 tick `ADD`로 갱신한다.
- 사라진 node, edge, label, axis에는 명시적으로 `DELETE`를 보낸다.
- 시작과 replay epoch 변경 때 전용 토픽에 `DELETEALL`을 보낸다.
- 유한 lifetime과 주기 발행으로 비정상 종료 뒤 ghost marker를 줄인다.
- RViz config와 launch는 MarkerArray, target fixed frame과 동일한 `use_sim_time`을 적용한다.
- trail과 mesh는 구현하지 않는다.

## 8. QoS와 현장 사전 조사

- 입력 QoS는 첨부만으로 알 수 없으므로 NUC에서 조사한다.
- 기본은 best effort, volatile, keep last, depth 10이다.
- 모든 입력 QoS를 설정 가능하게 하며 이름만으로 transient local을 선택하지 않는다.
- MarkerArray 출력은 reliable, volatile, keep last, depth 1이 기본이다.
- 입력 callback마다 발행하지 않고 최대 30 Hz timer로 제한한다.

### NOKOV 자료 반영

- `nokov SW-SDK/ROS-NOKOV Communication Setup.pdf`는 ROS 1 기반 참고 문서다.
- 문서는 VRPN Unit으로 millimeter/centimeter/meters를 제시하며 변경 시 ROS position도 달라진다고 설명한다.
- 문서 예시의 `frame_id`는 `world`지만 현재 ROS 2 출력도 같다고 단정하지 않는다.
- XINGYING Unit, Invert, Offset은 출력에 영향을 주므로 현장 probe에 함께 기록한다.
- visualizer는 upstream 설정을 추정해 scale, 반전, offset을 중복 적용하지 않는다.

~~~bash
printenv ROS_DISTRO
ros2 bag play --help
ros2 bag info /path/to/bag_directory
ros2 topic info -v /Body0_dynamic_Pelvis/pose
ros2 topic echo --once /Body0_dynamic_Pelvis/pose
ros2 topic hz /Body0_dynamic_Pelvis/pose
ros2 topic info -v /tf_static
ros2 topic echo --once /tf_static
ros2 run tf2_ros tf2_echo world mocap_origin
~~~

- probe에서 frame, stamp, 값 범위, quaternion norm, QoS, rate와 WRTLab 관계를 기록한다.
- bag의 `/tf_static`에 정확한 `world -> mocap_origin` edge가 있는지 확인한다.
- live와 bag 각각에서 `/clock`, `/tf_static`, pose publisher 수를 확인한다.

## 9. 구현 순서

1. `soccer_ws` Git 경계, ROS 2 배포판, Python과 RMW를 확인한다.
2. `ament_python` package, console entry point와 의존성을 만든다.
3. graph/runtime loader와 fail-fast validation을 만든다.
4. dynamic/static profile과 live/bag runtime config를 작성한다.
5. subscription, latest cache와 mm-to-m adapter를 구현한다.
6. timestamp, stale, TF 변환과 replay epoch 처리를 구현한다.
7. node, bone, label, axis와 marker 삭제 lifecycle을 구현한다.
8. launch의 clock 전파, bag player와 static publisher를 구현한다.
9. `build.sh`와 `start_skeleton_visualizer.sh` wrapper를 작성한다.
10. RViz config와 live·managed bag·external bag 실행 절차를 작성한다.
11. 실제 mocap으로 role, edge, frame과 WRTLab 의미를 검증한다.
12. 자동 시험과 dynamic 38개/static 42개 부하 시험을 수행한다.

## 10. 핵심 시험

- 정상 profile/runtime 파싱과 잘못된 enum·ID·topic·edge 거부
- Head/Neck처럼 slash가 포함된 전체 토픽 문자열 구독
- 일부 publisher 중단·복구 때 나머지 skeleton 유지
- NaN/Inf position 제외와 invalid quaternion에서 axis만 제외
- `[1000, 0, 0] mm`가 `[1, 0, 0] m` marker가 되는지 확인
- meter profile의 `[1, 0, 0]`은 그대로 유지되는지 확인
- 정적 TF translation에는 `0.001` scale이 적용되지 않는지 확인
- 원본 stamp의 TF 조회와 실패 source·edge 제외
- endpoint skew 초과 edge 제외
- marker 삭제, RViz 재접속과 재시작 뒤 ghost marker 부재
- YAML 토픽 변경이 rebuild 없이 반영되는지 확인
- best effort와 reliable 입력 publisher 연결 시험
- live에서 visualizer와 RViz2의 `use_sim_time=false` 확인
- bag에서 두 프로세스의 `use_sim_time=true` 확인
- 첫 `/clock` 전 대기와 clock 미수신 경고 확인
- bag pause 중 wall time이 지나도 stale 처리되지 않는지 확인
- resume 뒤 새 pose로 정상 갱신되는지 확인
- seek/loop 때 cache, TF buffer와 marker가 초기화되는지 확인
- rewind 전후 pose가 하나의 bone으로 연결되지 않는지 확인
- managed bag과 external bag 절차를 각각 확인
- identity bridge에서 `mocap_origin`의 1000 mm가 `world`의 1 m로 표시되는지 확인
- provider가 bag/external이면 launcher가 같은 edge를 만들지 않는지 확인
- 같은 pose topic의 live와 bag publisher 중복 경고 확인
- 두 shell script의 `bash -n` 검사와 실행 권한 확인
- workspace 밖에서 호출해도 올바른 root와 config를 찾는지 확인
- `install/setup.bash`가 없을 때 start script가 부작용 없이 fail-fast하는지 확인
- script 인자가 정확한 profile/runtime/RViz launch 인자로 변환되는지 확인
- 38개/42개 profile의 CPU, RSS, callback age와 RViz FPS 측정
- 30분 실행 중 cache 크기와 RSS가 계속 증가하지 않는지 확인

## 11. 실행 인터페이스

~~~bash
cd soccer_ws
./scripts/build.sh
./scripts/start_skeleton_visualizer.sh \
  --runtime live \
  --profile body0_dynamic \
  --rviz true
~~~

~~~bash
./scripts/start_skeleton_visualizer.sh \
  --runtime bag \
  --profile body0_dynamic \
  --rviz true
~~~

- start script는 system ROS 환경을 확인한 뒤 workspace `install/setup.bash`를 source한다.
- raw `colcon build`와 `ros2 launch` 명령도 디버깅용 기본 인터페이스로 유지한다.
- managed bag은 config path를 `--clock`과 함께 재생한다.
- external bag은 `play_from_launch: false`로 두고 별도 터미널에서 재생한다.
- 두 config 인자는 package-share 상대 경로와 외부 절대 경로를 지원한다.
- `rviz:=false`이면 MarkerArray publisher만 실행한다.
- 직접 `ros2 run`은 bag, RViz와 static provider를 자동 실행하지 않는 개발용이다.

## 12. 완료 기준과 산출물

- 토픽 문자열과 bone graph가 Python 코드에 하드코딩되지 않는다.
- graph/runtime config 교체만으로 dynamic/static과 live/bag을 전환한다.
- visualizer와 RViz2가 같은 clock과 target frame을 사용한다.
- millimeter position이 정확히 0.001배 된 meter marker로 표시된다.
- source 하나가 없어도 나머지 skeleton은 계속 보인다.
- frame이 다른 점을 변환 없이 잘못 연결하지 않는다.
- 선택한 provider에 따라 `world -> mocap_origin` edge가 정확히 하나 존재한다.
- identity bridge와 단위 변환 및 캘리브레이션의 차이를 문서화한다.
- stale/skew source와 ghost marker가 화면에 남지 않는다.
- visualizer executable은 원본 pose와 TF tree를 수정하지 않는다.
- README만으로 live, managed bag, external bag을 재현할 수 있다.
- 산출물은 package, graph/runtime config, launch, RViz, test, README와 두 workspace script다.

이번 구현의 성공 기준은 설정된 모캡 pose graph를 정확하고 안정적으로 화면에 보여주는 것이다.
IMU 추론, GT 생성과 좌표 캘리브레이션은 `skeleton_visualizer`에 포함하지 않는다.
