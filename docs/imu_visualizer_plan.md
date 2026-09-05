# `imu_visualizer` ROS 2 패키지 구현 계획

- 상태: native C++ 전환 구현 완료, 실제 ROS 2 Humble NUC GUI 검증 대기
- 기준일: 2026-09-05
- 대상 workspace: `Project_Soccer/soccer_ws`
- 새 ROS 2 package: `imu_visualizer`

## 1. 목표와 범위

- IMU 0번부터 8번까지의 numeric field를 native C++/Qt plot으로 시각화한다.
- 사용할 IMU 번호는 YAML의 `imu_indices`에서 선택하며 기본값은 0~8 전체다.
- live publisher와 managed/external rosbag 재생을 모두 지원한다.
- 사용법은 기존 `skeleton_visualizer`의 config와 wrapper 흐름에 맞춘다.
- 새 패키지는 IMU message를 보정, 필터링, 변환 또는 재발행하지 않는다.
- C++ QPainter plot을 물리량별로 구성해 하나의 Qt GUI로 묶는다.
- custom message, RViz, TF, marker, 로그 저장과 quaternion→Euler 변환은 제외한다.

## 2. 입력 토픽과 필드

- `/ebimu/imu_{index}/data`의 type은 `sensor_msgs/msg/Imu`다.
- `/ebimu/imu_{index}/mag`의 type은 `sensor_msgs/msg/MagneticField`다.
- `/ebimu/imu_{index}/battery`의 type은 `sensor_msgs/msg/BatteryState`다.
- `data`에서 orientation x/y/z/w, angular velocity x/y/z, acceleration x/y/z를 그린다.
- 각각 원본 quaternion, rad/s, m/s² 단위이며 별도의 값 변환을 적용하지 않는다.
- magnetic field는 `mag/magnetic_field/{x,y,z}`를 Tesla 단위로 그린다.
- battery는 기본적으로 필수값인 `battery/voltage`를 그린다.
- percentage와 covariance, enum, 문자열, 배열은 이번 구현 범위에서 제외한다.
- curve key는 dot이 아니라 `/data/angular_velocity/x` 같은 slash 표기를 쓴다.

## 3. 기본 plot 구성

- 최상위 C++ GUI process와 운영체제 창은 정확히 하나만 실행한다.
- 창 내부에 orientation, angular velocity, acceleration, magnetic field, voltage 탭을 둔다.
- 각 탭은 독립 좌표축을 가진 native C++ plot widget 하나를 포함한다.
- 서로 다른 단위의 전체 126개 curve를 한 좌표축에 합치지 않는다.
- 상단 IMU 0~8 체크박스로 모든 탭에 표시할 센서를 동적으로 선택한다.
- 시작 시 profile의 첫 번째 IMU 하나만 선택하고 필요할 때 비교 센서를 추가한다.
- profile의 `plots`가 false인 물리량 탭은 만들지 않는다.
- 최상위 팝업 여러 개, 창 자동 배치와 고정 색상 지정은 구현 범위에서 제외한다.

## 4. 예상 package 구조

- workspace script는 기존 공용 `build.sh`와 새 `start_imu_visualizer.sh`를 사용한다.
- package metadata는 `package.xml`, `CMakeLists.txt`와 README로 구성한다.
- C++ module은 config, topic layout, collector, ring buffer, plot widget, main window와
  process/runtime orchestration으로 나눈다.
- profile/runtime YAML과 C++ config/ring-buffer 테스트를 함께 둔다.
- 구현 기반은 C++17, `ament_cmake`, `rclcpp`와 Qt5 Widgets로 한다.
- readiness 로직은 같은 C++ process에서 payload를 받기 전에 ROS graph의
  publisher/topic/type을 확인한다.
- 주요 의존성은 `rclcpp`, `sensor_msgs`, `rosbag2_interfaces`, `ros2bag`,
  `yaml_cpp_vendor`, `ament_index_cpp`, `qtbase5-dev`다.
- `skeleton_visualizer` module을 import하지 않고 독립 package로 유지한다.

## 5. profile config 계약

~~~yaml
schema_version: 1
profile_name: all_imus
imu_indices: [0, 1, 2, 3, 4, 5, 6, 7, 8]
topic_prefix: /ebimu/imu_{index}
plots: {
  orientation: true, angular_velocity: true, linear_acceleration: true,
  magnetic_field: true, battery_voltage: true
}
render:
  refresh_interval_ms: 100
  history_seconds: 30.0
  downsampling_factor: 4
~~~

- `imu_indices`는 0~8 범위의 중복 없는 정수 목록이어야 한다.
- 빈 목록, 중복 ID, bool, 음수와 8보다 큰 ID는 거부한다.
- `topic_prefix`는 absolute ROS topic이고 `{index}` placeholder를 정확히 하나 포함해야 한다.
- 알려진 plot key만 허용하며 오타와 알 수 없는 key는 config 오류로 거부한다.
- config 변경은 재실행으로 반영하며 hot reload는 지원하지 않는다.
- 활성 탭의 기본 갱신 주기는 `refresh_interval_ms: 100`이다.
- curve별 기본 보관 구간은 `history_seconds: 30.0`이며 숨은 탭은 렌더링하지 않는다.
- `downsampling_factor`는 1~10000의 정수이며 기본값은 4다.

## 6. live/bag runtime과 실행 흐름

- C++ CLI 인자는 `--profile-config`, `--runtime-config`, `--bag`으로 제한한다.
- live config는 `mode: live`, `use_sim_time: false`, `topic_wait_timeout_sec`를 가진다.
- live에서는 선택된 source topic publisher가 graph에 나타날 때까지 readiness 단계가 기다린다.
- timeout이면 누락된 topic 전체를 출력하고 빈 GUI 창을 만들지 않고 종료한다.
- bag config는 `play_from_launch`, `path`, `rate`, `loop`, `start_paused`, `delay_sec`를 가진다.
- managed bag은 player를 먼저 시작하고 `--clock --delay <sec>`를 적용한다.
- readiness 성공 후 같은 process에서 단일 native Qt dashboard를 표시한다.
- managed player는 일시정지 상태로 publisher를 만들고 공유 raw-topic 구독 뒤 자동 재개한다.
- runtime의 `start_paused: true`이면 자동 재개하지 않고 사용자가 재개한다.
- managed bag 종료 시 C++ dashboard도 종료한다.
- external bag은 `play_from_launch: false`로 두고 외부 player가 publisher를 먼저 개설하게 한다.
- skeleton과 같이 볼 때 player는 한 프로그램만 소유하고 다른 쪽은 live mode로 붙는다.

## 7. wrapper와 빌드

- `scripts/build.sh` 한 번으로 workspace에서 발견되는 모든 ROS package를 빌드한다.
- 기존 `--packages-select skeleton_visualizer` 제한을 제거하고 `colcon build --symlink-install`을 사용한다.
- 별도 `build_imu_visualizer.sh`는 만들지 않는다.
- `start_imu_visualizer.sh`는 `--runtime live|bag`, `--profile`, `--profile-config`, `--runtime-config`, `--bag`을 받는다.
- 상대 기본 config는 package-share, 명시한 override는 caller directory 기준으로 해석한다.
- 공백 경로를 보존하고 `ROS_DISTRO`, overlay, `ros2`, GUI display를 선검사한다.
- 공용 build wrapper는 각 package 존재를 하드코딩하지 않고 colcon discovery에 맡긴다.
- 두 wrapper는 자동 dependency 설치, sudo, 기존 build 삭제를 수행하지 않는다.

## 8. 수집·buffer·렌더링 성능 구조

- curve field별 subscriber를 만들지 않고 raw source topic당 subscriber 하나를 공유한다.
- IMU 9개의 `/data`, `/mag`, `/battery`를 전부 쓰는 최대 구성도 subscription은 27개다.
- 각 callback은 message field를 한 번만 추출해 필요한 curve buffer에 분배한다.
- curve buffer는 최근 `history_seconds` 구간만 유지하는 thread-safe ring buffer다.
- 시간순으로 들어온 샘플을 그대로 append하며 갱신마다 전체 정렬하지 않는다.
- source topic의 timestamp가 직전 값보다 작아지면 loop, seek 또는 clock epoch
  변경으로 보고 모든 buffer를 atomically clear한다.
- 현재 보이는 탭만 `refresh_interval_ms`마다 snapshot을 그리고 숨은 탭은
  `setData()`를 호출하지 않는다.
- 탭 전환 시 새로 보이는 탭을 현재 ring buffer snapshot으로 즉시 갱신한다.
- native QPainter renderer는 `downsampling_factor`의 고정 factor와 peak
  min/max 보존 방식을 사용하고 현재 history 범위 밖의 점을 그리지 않는다.
- ROS callback은 bounded multi-threaded executor에서 처리하고 Qt GUI는 main
  thread에서 처리해 수집과 화면 repaint가 서로 직접 막지 않게 한다.
- raw source별 callback group은 서로 분리하되 각 group은 직렬화해 같은 source의
  timestamp 순서와 topic 간 병렬 처리를 함께 유지한다.
- downsampling과 clipping의 오름차순 x축 전제는 in-order append와 rollback clear로 유지한다.

## 9. 검증 계획

- C++ config 단위 테스트로 ID 범위, render 주기·이력 제약,
  그룹별 curve 개수와 순서를 검증한다.
- topic-layout test/검토로 topic 27개, slash field path, 그룹 순서와 IMU별 분리를 확인한다.
- ring buffer test로 30초 trim, in-order 보존, timestamp rollback clear와 thread safety를 확인한다.
- collector/GUI smoke test로 첫 IMU 기본 선택, raw topic당 단일 구독과 비활성 탭 제외를 확인한다.
- runtime smoke test로 live에서 bag process가 없고 managed bag에는 clock/delay가 붙는지 확인한다.
- readiness smoke test로 즉시 성공, 지연 발견, timeout과 누락 topic 오류를 확인한다.
- wrapper test로 실행 권한, Bash 문법, 공백 경로와 잘못된 인자를 확인한다.
- build test로 단일 실행이 package 선택 제한 없이 전체 workspace build를 호출하는지 확인한다.
- ROS 없는 환경에서는 ring buffer, topic 구성과 Qt widget 문법을 독립적으로 검증한다.
- NUC에서는 단일 GUI, 탭/체크 선택, subscription 최대 27개,
  숨은 탭 render 중지와 live/bag 종료를 확인한다.
- 실제 Qt display에서 GUI smoke test와 CPU/RSS 및 skeleton marker rate를 비교한다.

## 10. 비수정 경계와 완료 조건

- 기존 skeleton runtime code, RViz, topic logger, config와 launch는 수정하지 않는다.
- workspace 공용 `scripts/build.sh`는 전체 package build 용도로만 최소 수정한다.
- 공용 build script를 검사하던 기존 test는 새 전체-build 계약에 맞게 갱신한다.
- 새 package는 IMU 값을 읽기만 하며 원본 topic이나 메시지 내용에는 영향을 주지 않는다.
- live 명령으로 C++ GUI 하나와 물리량 탭이 선택한 IMU 데이터를 표시해야 한다.
- bag 명령으로 GUI 구독 준비 뒤 bag이 재생되고 같은 탭에서 데이터를 표시해야 한다.
- 누락 topic이 있으면 빈 창을 띄우지 않고 정확한 topic 이름으로 실패해야 한다.
- 자동 테스트와 NUC GUI smoke test가 통과하면 구현 완료로 판단한다.
