# imu_visualizer

`imu_visualizer`는 EBIMU의 원본 ROS 2 topic을 하나의 탭형 rqt GUI에서
비교하는 visualization 전용 package다. 각 탭의 그래프는 stock `rqt_plot`
widget을 사용한다. 메시지를 변환하거나 재발행하지 않으며 로그 파일도 만들지
않는다.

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

활성 탭은 기본 100ms(10Hz), 숨은 탭은 1000ms(1Hz)마다 갱신한다. 숨은 탭도 수신
데이터를 1초 단위로 모아 반영하므로 탭을 바꿔도 해당 구간의 이력이 유지된다.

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

시작 script는 workspace의 `install/setup.bash`를 source하고
`imu_visualizer.launch.py`를 실행한다. 어느 경로에서 호출해도 workspace를
정확히 찾지만, `ROS_DISTRO`와 GUI용 `DISPLAY` 또는 `WAYLAND_DISPLAY`가 먼저
설정되어 있어야 한다.

launch는 활성화된 plot group에 필요한 topic 이름과 message type을 ROS graph에서
확인한다. 모든 topic이 준비된 뒤에만 단일 GUI를 열며, 제한 시간 안에 준비되지
않으면 누락된 topic/type 목록을 출력하고 종료한다. 이 검사는 payload를 구독하거나
값을 변경하지 않는다.

## Managed bag 재생

`--bag`을 주면 bag runtime으로 지정한 recording을 launch가 직접 한 번 재생한다.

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
만든다. GUI가 기본 선택 IMU의 rqt plot 구독을 생성한 뒤, `start_paused: false`이면
자동으로 재생을 시작한다. 이 순서로 짧은 bag의 시작 부분이 GUI 준비 전에 지나가는
문제를 막는다.

`start_paused: true`로 지정한 managed bag은 자동 재개하지 않는다. 준비 후 다음
서비스를 호출하면 된다.

```bash
ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume "{}"
```

`play_from_launch: false`이면 path override 없이 이미 외부에서 실행 중인 player를
기다리는 external bag 방식이다. `play_from_launch: true`이고 `path`가 유효하면
`--bag`을 생략해도 launch가 해당 bag을 직접 재생한다.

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
  hidden_refresh_interval_ms: 1000
```

`refresh_interval_ms`는 현재 보이는 탭의 갱신 주기이고,
`hidden_refresh_interval_ms`는 숨은 탭의 갱신 주기다. 단위는 밀리초이며 숨은 탭의
값은 보이는 탭의 값보다 작게 설정할 수 없다. 두 항목을 생략하면 각각 100과 1000을
사용한다.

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

## GUI 선택 방식과 stock rqt_plot 제약

- 최상위 rqt 창은 하나다.
- orientation, angular velocity, linear acceleration, magnetic field와 battery는
  각각 별도 탭과 좌표축을 사용한다.
- IMU 체크박스를 켜거나 끄면 모든 활성 탭에서 그 IMU의 curve가 추가되거나 제거된다.
- 각 탭에 포함된 stock rqt_plot의 topic 입력과 pause/clear/autoscroll 기능도 그대로
  사용할 수 있다.
- `rqt_plot`은 PyQtGraph를 우선 사용한다. 시작 로그의 `IMU plot backend`가
  `PyQtGraph`인지 확인할 수 있으며, 다른 backend로 fallback하면 경고를 출력한다.

이 package는 stock `rqt_plot`의 수집 및 시간축 동작을 그대로 사용한다. 따라서
header stamp가 과거인 bag에서는 x축 offset이 음수로 보일 수 있고, loop 또는
seek 시 기존 curve와 새 curve가 겹치거나 시간이 역행해 보일 수 있다. 이것은
IMU 값을 수정한 결과가 아니다.

기본 bag config는 `loop: false`다. 동일 recording을 다시 관찰할 때는 launch를
재시작하는 방식을 권장한다. 정확한 bag 시작 기준 x축, curve 초기화 또는 반복
구간 분리가 필요하면 custom plotter가 필요하며 현재 package 범위에는 포함되지
않는다.

## 문제 확인

- `install/setup.bash is missing`: `./scripts/build.sh`를 먼저 실행한다.
- `ROS_DISTRO is not set`: `/opt/ros/<distro>/setup.bash`를 source한다.
- `DISPLAY or WAYLAND_DISPLAY`: GUI가 연결된 terminal이나 올바른 SSH forwarding을
  사용한다.
- readiness timeout: 출력된 topic 이름이 `ros2 topic list -t`에 같은 type으로
  존재하는지 확인하고, 필요하면 runtime의 `topic_wait_timeout_sec`를 늘린다.
- curve가 많아 복잡함: 상단 체크박스에서 비교할 IMU만 남긴다.
