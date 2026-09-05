# imu_visualizer

`imu_visualizer`는 EBIMU의 원본 ROS 2 topic을 하나의 native C++/Qt GUI에서
비교하는 visualization 전용 package다. C++ 공유 subscriber가 원본 message를
받아 물리량별 탭에 직접 표시한다. Python, rqt plugin, `rqt_plot`, PyQtGraph를
runtime에 사용하지 않으며 메시지를 변환·재발행하거나 로그 파일을 만들지 않는다.

## 기본 구성

기본 profile은 IMU 0~8을 대상으로 최상위 GUI 창 하나를 실행한다. 창 안에는
활성화된 물리량별 탭이 최대 5개 생긴다.

| 탭 | 입력 field | 선택 IMU당 curve 수 |
| --- | --- | ---: |
| orientation | `/data/orientation/{x,y,z,w}` | 4 |
| angular velocity | `/data/angular_velocity/{x,y,z}` | 3 |
| linear acceleration | `/data/linear_acceleration/{x,y,z}` | 3 |
| magnetic field | `/mag/magnetic_field/{x,y,z}` | 3 |
| battery voltage | `/battery/voltage` | 1 |

창 위쪽의 IMU 체크박스로 표시할 센서를 선택한다. 시작 시에는 profile의 첫 번째
IMU만 선택되며, 다른 IMU는 비교가 필요할 때 추가한다. 따라서 126개 curve를 한
좌표축에 겹치거나 최상위 창 여러 개를 생성하지 않는다. 각 물리량 탭은 서로 다른
좌표축이며 선택한 IMU의 해당 성분만 포함한다.

활성 탭만 기본 100ms(10Hz)마다 그린다. 숨은 탭은 렌더링하지 않지만
공유 ring buffer는 모든 활성 source의 최근 30초 데이터를 계속 보관한다.
탭을 바꾸면 해당 탭이 이 buffer snapshot으로 즉시 갱신된다.

## 의존성 및 빌드

시스템 ROS 2 환경을 먼저 source한 뒤 workspace 공용 script를 실행한다.
`build.sh`는 `src` 아래에서 발견된 `skeleton_visualizer`, `imu_visualizer` 등
모든 ROS package를 한 번에 빌드한다.

```bash
cd /path/to/Project_Soccer/soccer_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
./scripts/build.sh
```

별도의 `build_imu_visualizer.sh`는 없다. 시작 script는 자동 빌드, dependency
설치 또는 기존 build 결과 삭제를 수행하지 않는다.

## Live 실행

IMU publisher가 현재 ROS graph에 떠 있는 상태에서 실행한다.

```bash
./scripts/start_imu_visualizer.sh
```

기본값은 다음과 같다.

```text
--runtime live
--profile all_imus
```

시작 script는 workspace의 `install/setup.bash`를 source하고 내부적으로
`ros2 run imu_visualizer imu_visualizer`를 실행한다. 어느 경로에서 호출해도
workspace를 정확히 찾지만, `ROS_DISTRO`와 GUI용 `DISPLAY` 또는
`WAYLAND_DISPLAY`가 먼저 설정되어 있어야 한다.

C++ 실행 파일은 활성화된 plot group에 필요한 topic 이름, publisher와 message
type을 ROS graph에서 확인한다. 모든 topic이 준비된 뒤에만 단일 GUI를 열며,
제한 시간 안에 준비되지 않으면 누락된 topic/type 목록을 출력하고 종료한다.
이 검사는 payload나 원본 값을 변경하지 않는다.

## Managed bag 재생

`--bag`을 주면 bag runtime으로 지정한 recording을 C++ 프로그램이 별도
`ros2 bag play` process로 직접 재생한다.

```bash
./scripts/start_imu_visualizer.sh \
  --runtime bag \
  --bag "/data/recordings/imu trial"
```

명시한 상대 경로는 script가 아니라 현재 shell directory를 기준으로 해석된다.
공백이 들어간 경로도 그대로 전달된다. `--bag`은 `--runtime bag`과 함께 사용해야
하며, path override가 주어지면 `play_from_launch`가 자동으로 활성화된다.

Managed player에는 runtime config의 `rate`, `loop`, `start_paused`, `delay_sec`와
`--clock`이 적용된다. player는 내부적으로 일시정지 상태에서 publisher를 먼저
만든다. GUI의 공유 원본-topic 구독이 준비된 뒤 `start_paused: false`이면
자동으로 재생을 시작한다. 이 순서로 짧은 bag의 시작 부분이 GUI 준비 전에 지나가는
문제를 막는다.

`start_paused: true`로 지정한 managed bag은 자동 재개하지 않는다. 준비 후 다음
서비스를 호출하면 된다.

```bash
ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume "{}"
```

`play_from_launch: false`이면 path override 없이 이미 외부에서 실행 중인 player를
기다리는 external bag 방식이다. `play_from_launch: true`이고 `path`가 유효하면
`--bag`을 생략해도 C++ 실행 파일이 해당 bag을 직접 재생한다.

```bash
./scripts/start_imu_visualizer.sh --runtime bag
```

## Config 선택과 override

Package 기본 config는 다음 위치에 있다.

```text
config/profiles/all_imus.yaml
config/runtime/live.yaml
config/runtime/bag.yaml
```

다른 IMU 조합은 profile YAML의 `imu_indices`를 바꿔 지정한다. 유효한 index는
0~8이고, 중복이나 빈 목록은 허용되지 않는다. `plots`에서 필요 없는 group을
`false`로 끌 수 있지만 최소 하나는 활성화해야 한다.

```yaml
schema_version: 1
profile_name: imu_0_3_8
imu_indices: [0, 3, 8]
topic_prefix: /ebimu/imu_{index}
plots:
  orientation: true
  angular_velocity: true
  linear_acceleration: true
  magnetic_field: true
  battery_voltage: true
render:
  refresh_interval_ms: 100
  history_seconds: 30.0
  downsampling_factor: 4
```

`refresh_interval_ms`는 현재 보이는 탭의 갱신 주기(밀리초)다.
`history_seconds`는 curve별 C++ ring buffer에 보관할 최근 이력 길이(초)다.
`downsampling_factor`는 native renderer의 고정 `peak` downsampling factor다.
`1`이면 점 축소를 하지 않고, 값이 클수록 더 적은 점을 렌더링하는 대신
시간축 세부 표현이 줄어든다. 허용 범위는 1~10000이고 기본값은 4다.
숨은 탭은 갱신 주기가 없으며 렌더링을 완전히 중지한다. 세 항목을
생략하면 각각 100, 30.0, 4를 사용한다.

별도 파일은 다음처럼 전달한다.

```bash
./scripts/start_imu_visualizer.sh \
  --profile-config ./my_configs/three_imus.yaml \
  --runtime-config ./my_configs/live_slow_wait.yaml
```

지원 option은 `./scripts/start_imu_visualizer.sh --help`에서 확인할 수 있다.
`--profile all_imus`는 package에 포함된 profile을 고르는 간편 option이고,
사용자 정의 이름의 profile은 `--profile-config`로 전달한다.

## 두 visualizer와 bag을 함께 사용할 때

한 bag에는 player owner가 하나만 있어야 한다. 예를 들어
`skeleton_visualizer`가 `--runtime bag --bag ...`으로 player를 실행했다면
`imu_visualizer`에서는 같은 bag player를 또 만들지 말고 외부 재생을 기다리는
bag runtime 또는 상황에 맞는 live runtime을 사용한다. 반대 구성도 동일하다.

## GUI 선택 방식과 C++ 성능 구조

- 최상위 native Qt 창은 하나다.
- orientation, angular velocity, linear acceleration, magnetic field와 battery는
  각각 별도 탭과 좌표축을 사용한다.
- IMU 체크박스 선택은 모든 물리량 탭에 공통으로 적용된다.
  현재 탭의 curve만 즉시 구성하고, 숨은 탭은 사용자가 열 때 선택 상태를 반영한다.
- curve 126개가 각각 구독하지 않고, IMU별 `/data`, `/mag`, `/battery`를
  한 번씩만 구독한다. IMU 9개를 모두 쓰면 raw subscription은 최대 27개다.
- 각 source의 publisher endpoint를 보고 reliable/best-effort와
  transient-local/volatile QoS를 기존 동작과 동일하게 선택한다.
- 하나의 message callback에서 필요한 field를 추출해 curve별 30초 ring buffer에
  분배한다. 갱신할 때 timestamp 전체를 재정렬하지 않는다.
- 같은 source topic의 timestamp가 직전 값보다 작아지면 bag loop/seek 또는
  clock epoch 변경으로 판단하고 모든 ring buffer를 비운 뒤 새 구간을 시작한다.
- 숨은 탭은 ROS 데이터를 보관만 하고 `setData()`를 호출하지 않는다.
- native QPainter renderer가 현재 `history_seconds` 구간만 clip하고 설정 가능한
  고정-factor `peak` downsampling으로 bucket의 최솟값·최댓값을 보존한다.
- ROS callback은 최대 4개 executor thread에서 처리되고 GUI는 Qt main thread에서
  동작한다. source별 callback group은 직렬화해 같은 topic의 message 순서를
  보존하되 서로 다른 source는 병렬 처리한다. buffer mutex 구간은 source message
  하나의 append 또는 현재 탭 snapshot으로 제한한다.

다운샘플링과 clipping은 x 데이터가 시간순으로 저장된다는 전제를 사용한다.
따라서 callback은 정상 시간순 message를 정렬 없이 append하고, timestamp 역행
감지 시 이전 epoch을 즉시 제거한다. IMU 값 자체는 수정하지 않는다.

## 문제 확인

- `install/setup.bash is missing`: `./scripts/build.sh`를 먼저 실행한다.
- `ROS_DISTRO is not set`: `/opt/ros/<distro>/setup.bash`를 source한다.
- `DISPLAY or WAYLAND_DISPLAY`: GUI가 연결된 terminal이나 올바른 SSH forwarding을
  사용한다.
- readiness timeout: 출력된 topic 이름이 `ros2 topic list -t`에 같은 type으로
  존재하는지 확인하고, 필요하면 runtime의 `topic_wait_timeout_sec`를 늘린다.
- curve가 많아 복잡함: 상단 체크박스에서 비교할 IMU만 남긴다.
- 이전 Python 설치 결과가 남아 이상하게 실행됨: `./scripts/build.sh`로 새
  `ament_cmake` package를 다시 빌드한 뒤 새 terminal에서 overlay를 source한다.
