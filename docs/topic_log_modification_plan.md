# `skeleton_visualizer` 토픽 발행 로그 기능 수정 계획

- 상태: 구현 완료, ROS 2 NUC 통합 검증 대기
- 기준일: 2026-09-04
- 대상 workspace: `Project_Soccer/soccer_ws`
- 대상 package: `skeleton_visualizer`
- 최종 산출물: `soccer_ws/logs/topic_log.png`

## 1. 목적

- `start_skeleton_visualizer.sh`로 실행한 한 세션의 토픽 수신 시점을 기록한다.
- 정상 종료되면 RViz 화면과 별개인 정적 PNG 로그를 남긴다.
- PNG는 전체 N개 토픽을 1열 N행의 독립 subplot으로 표시한다.
- 각 callback 수신 시각에 작은 빨간 점 하나를 찍는다.
- 점을 선으로 연결하지 않아 무수신 구간을 임의로 메우지 않는다.
- IMU와 모캡 pose를 같은 시간축에서 비교할 수 있게 한다.
- 이를 통해 RViz 단절 시점과 실제 메시지 수신 단절 시점의 일치 여부를 판단한다.

## 2. 진단 결과의 정확한 의미

- 이 그림이 직접 증명하는 것은 logger callback에 메시지가 도착했는지 여부다.
- 무수신은 upstream 미발행, DDS 전달 손실, QoS 불일치 또는 logger 과부하일 수도 있다.
- pose 행은 연속인데 RViz만 끊기면 payload, timestamp, TF, stale 또는 marker 경로를 본다.
- 이 PNG만으로 pose가 NaN인지, 값이 고정됐는지, 좌표가 튀었는지는 판별하지 않는다.
- payload 분석 기능은 이번 최소수정 범위에 포함하지 않는다.
- 토픽마다 발행 주기가 다르므로 battery/event의 성긴 점을 곧바로 장애로 해석하지 않는다.

## 3. 현재 코드에서 확인된 제약

- 실행 진입점은 `scripts/start_skeleton_visualizer.sh`다.
- 현재 launch는 visualizer, 선택적 RViz, static TF, 선택적 bag player만 실행한다.
- 기존 `skeleton_visualizer/node.py`는 선택한 graph profile의 active pose만 구독한다.
- `body0_dynamic`은 38개 중 active 35개만 구독한다.
- `body0_static`은 42개 중 active 39개만 구독한다.
- 두 profile의 `PelvisWRTLab`, `TrunkWRTLab`, `ROffset`은 비활성 상태다.
- 기존 node는 `PoseStamped` 전용이어서 IMU와 ROS 기반 토픽을 받을 수 없다.

## 4. 첨부 토픽 inventory 기준

- 첨부된 Published topic은 고유 이름 기준 113개다.
- publisher endpoint 수는 총 117개다.
- `/parameter_events`와 `/rosout`만 각각 publisher가 3개이며 나머지는 1개다.

| 분류 | 타입 | 토픽 수 |
|---|---|---:|
| dynamic mocap | `geometry_msgs/msg/PoseStamped` | 38 |
| static mocap | `geometry_msgs/msg/PoseStamped` | 42 |
| IMU battery | `sensor_msgs/msg/BatteryState` | 9 |
| IMU data | `sensor_msgs/msg/Imu` | 9 |
| IMU magnetometer | `sensor_msgs/msg/MagneticField` | 9 |
| IMU 통합 문자열 | `std_msgs/msg/String` | 1 |
| bag read event | `rosbag2_interfaces/msg/ReadSplitEvent` | 1 |
| bag write event | `rosbag2_interfaces/msg/WriteSplitEvent` | 1 |
| parameter event | `rcl_interfaces/msg/ParameterEvent` | 1 |
| ROS log | `rcl_interfaces/msg/Log` | 1 |
| dynamic TF | `tf2_msgs/msg/TFMessage` | 1 |

- 합계는 pose 80개, EBIMU 계열 28개, 그 외 ROS 토픽 5개다.
- `/Body0_*_Head/Neck/pose`처럼 이름 중간에 slash가 있는 토픽도 원문 그대로 처리한다.
- 첨부의 10개 메시지 타입은 모두 import 및 subscription 성공 대상이다.

## 5. 최소수정 설계

- 기존 시각화 노드와 분리된 `topic_activity_logger` Python node를 같은 package에 추가한다.
- launch가 visualizer와 logger를 별도 프로세스로 함께 실행한다.
- logger 장애가 pose cache나 MarkerArray callback 상태를 직접 오염시키지 않게 한다.
- live와 bag 양쪽 runtime에서 logger를 실행한다.
- 새 YAML, ROS message/service, on/off 옵션은 만들지 않고 기존 명령을 유지한다.

## 6. 토픽 발견 및 구독 방식

- node 시작 직후 ROS graph의 `get_topic_names_and_types()`를 조회한다.
- publisher endpoint가 하나 이상인 토픽만 신규 기록 대상으로 등록한다.
- DDS discovery 지연과 늦게 시작한 publisher를 위해 짧은 주기로 graph를 재조회한다.
- 한번 등록한 토픽은 publisher가 사라져도 subscription과 subplot 행을 유지한다.
- 실행 중 새 토픽이 나타나면 새 subscription을 만들고 최종 그림에 행을 추가한다.
- 토픽 정렬은 `Body0_dynamic`, `Body0_static`, `ebimu`, 기타 순으로 고정한다.
- 첨부 목록 외 토픽도 실제 실행 중 publisher가 있으면 기록한다.
- 따라서 최종 N은 첨부 기준 113보다 커질 수 있다.
- `/skeleton_visualizer/markers`, `/tf_static`, `/clock`도 실행 중 발견되면 숨기지 않는다.
- callback에서는 `/rosout` 피드백을 막기 위해 per-message log를 출력하지 않는다.

## 7. 동적 메시지 타입 처리

- 발견 결과의 ROS type 문자열을 `rosidl_runtime_py.utilities.get_message()`로 불러온다.
- callback은 모든 타입에서 동일하게 수신 시각 하나만 추가한다.
- 메시지 필드는 역참조하지 않는다.
- type support를 import할 수 없는 새 토픽은 node 전체를 종료시키지 않는다.
- 다중/unsupported type은 빈 행에 상태를 남기되 첨부 113개에서는 실패 0개를 요구한다.

## 8. QoS 원칙

- 기록용 subscription은 `BEST_EFFORT`, `VOLATILE`, `KEEP_LAST`, depth 1을 사용한다.
- callback 작업은 topic별 timestamp append 한 번으로 제한한다.
- QoS incompatible event는 topic 이름과 함께 한 번만 경고한다.

## 9. 시간축 및 저장 데이터 계약

- 모든 타입에 공통인 local monotonic receive time을 사용한다.
- 메시지 `header.stamp`는 타입마다 없거나 의미가 달라 공통 x축으로 쓰지 않는다.
- ROS system clock 변경에도 x축이 뒤로 가지 않도록 `time.monotonic_ns()`를 사용한다.
- 종료 시각을 공통 x축의 오른쪽 끝으로 정의한다.
- 각 점은 `(receive_monotonic_ns - session_start_ns) / 1e9`로 계산한다.
- bag pause 중에는 wall elapsed time이 흐르므로 pause 구간이 공백으로 보인다.
- timestamp는 Python 정수 배열 또는 동등한 compact 구조로 저장한다.
- 이번 단계에서는 rate, payload, publisher GID를 별도 파일로 저장하지 않는다.

## 10. `topic_log.png` 표현 규칙

- matplotlib의 headless `Agg` backend를 사용한다.
- subplot은 `nrows=N`, `ncols=1`, `sharex=True`로 만든다.
- y값은 고정된 한 높이를 사용하고 y tick은 숨긴다.
- 이벤트는 작은 빨간 원형 scatter로 표시한다.
- 이벤트 사이를 선분으로 연결하지 않는다.
- 각 행 왼쪽에는 생략하지 않은 전체 topic 이름을 표시한다.
- x축은 모든 행에서 동일한 `elapsed time (seconds)` 범위를 사용한다.
- x tick label은 최하단 subplot에만 표시한다.
- 연한 회색 세로 grid와 흰 배경을 사용한다.
- 외곽선과 subplot 간격은 첨부된 `pnp_analysis.png`처럼 얇고 조밀하게 둔다.
- 전체 제목에는 세션 시작 시각, duration, topic 수, 총 message 수를 표시한다.
- figure 폭은 약 18 inch, 높이는 N에 비례시키며 150 DPI 이상으로 저장한다.
- 토픽이 발견됐지만 message가 0개면 빈 subplot 자체를 반드시 남긴다.
- 토픽이 하나도 발견되지 않아도 오류 대신 설명 문구가 있는 PNG를 남긴다.

## 11. 출력 경로와 파일 수명

- wrapper가 절대 경로 `${WORKSPACE_ROOT}/logs/topic_log.png`를 launch 인자로 전달한다.
- logger는 시작 시 `soccer_ws/logs` 디렉터리를 생성하고 쓰기 가능 여부를 확인한다.
- 그림은 종료 시 같은 디렉터리의 임시 PNG에 먼저 저장한다.
- 저장 성공 후 `os.replace()`로 `topic_log.png`를 원자적으로 교체한다.
- 기본 정책은 최신 정상 종료 세션이 이전 `topic_log.png`를 덮어쓰는 것이다.
- archive 파일이나 CSV/JSON sidecar는 이번 범위에 추가하지 않는다.

## 12. 종료 처리

- 여기서 종료는 RViz 창만 닫는 것이 아니라 전체 `ros2 launch`의 정상 종료를 뜻한다.
- `KeyboardInterrupt`와 `ExternalShutdownException` 뒤 `finally`에서 plot을 한 번 저장한다.
- managed bag 종료로 launch shutdown이 발생해도 같은 저장 경로를 거친다.
- plot 함수는 중복 호출되어도 한 파일만 생성하도록 idempotent guard를 둔다.
- matplotlib import와 figure 생성은 종료 단계에서만 수행한다.
- logger에만 SIGTERM 120초, 후속 SIGKILL 30초의 종료 유예를 적용한다.
- 저장 성공/실패와 절대 경로, N, duration, message 수를 console에 출력한다.
- `SIGKILL`, 전원 차단, OS crash에서는 종료 코드를 실행할 수 없어 PNG를 보장하지 않는다.

## 13. 파일별 예정 변경

- 신규 `skeleton_visualizer/topic_activity_logger.py`: 발견, 구독, timestamp 수집, PNG 저장.
- 수정 `launch/skeleton_visualizer.launch.py`: logger Node와 output path 인자 추가.
- 수정 `scripts/start_skeleton_visualizer.sh`: workspace 기준 절대 PNG 경로 전달.
- 수정 `setup.py`: `topic_activity_logger` console entry point와 matplotlib 설치 의존성 반영.
- 수정 `package.xml`: `rosidl_runtime_py`, `sensor_msgs`, `tf2_msgs` 의존성 추가.
- 수정 `package.xml`: `rcl_interfaces`, `rosbag2_interfaces`, `python3-matplotlib` 의존성 확인·추가.
- 신규 `test/test_topic_activity_logger.py`: 정렬, 시간 변환, 빈 행, gap plot 시험.
- 수정 `test_scripts.py`, `test_ros_imports.py`: 새 launch 인자·action·module 기대값 반영.
- 소폭 수정 `src/skeleton_visualizer/README.md`: 자동 생성 위치와 해석 한계 설명.
- 소폭 수정 `.gitignore`: runtime 산출물인 `/logs/` 제외.
- 이번 계획 문서 외에 graph/runtime YAML 파일은 추가하지 않는다.

## 14. 명시적 수정 금지 영역

- 기존 `skeleton_visualizer/node.py`의 pose callback과 render timer를 수정하지 않는다.
- `pose_cache.py`, `time_policy.py`, `frame_transformer.py`, marker 관련 모듈을 수정하지 않는다.
- dynamic/static source enable 상태, skeleton edge와 graph profile YAML을 수정하지 않는다.
- `live.yaml`, `bag.yaml`의 clock 및 static transform 정책을 수정하지 않는다.
- `rviz/skeleton_visualizer.rviz`를 수정하지 않는다.
- `/skeleton_visualizer/markers`의 타입, QoS, frame, rate를 수정하지 않는다.
- pose 값, 단위, frame, TF 또는 marker를 logger가 보정·재발행하지 않는다.
- 기존 RViz 시각화 모양과 stale/삭제 동작은 그대로 유지한다.

## 15. 자동 시험 계획

- slash가 중간에 있는 `Head/Neck` topic 문자열이 보존되는지 시험한다.
- synthetic 20 Hz 연속 토픽의 점들이 전 구간에 존재하는지 시험한다.
- 중간 2초가 빈 synthetic 토픽에서 명확한 수평 공백이 생기는지 시험한다.
- 0-message 토픽도 독립 subplot을 갖는지 시험한다.
- 실행 중 늦게 발견된 토픽이 최초 수신 시각부터 기록되는지 시험한다.
- publisher가 사라졌다 돌아와도 동일한 행을 재사용하는지 시험한다.
- unsupported type 하나가 다른 토픽 기록을 중단시키지 않는지 시험한다.
- N=113일 때 figure가 1열 113행이며 PNG 저장이 완료되는지 시험한다.
- `bash -n scripts/start_skeleton_visualizer.sh`를 통과하는지 확인한다.
- 기존 package 전체 pytest가 그대로 통과하는지 확인한다.

## 16. NUC 통합 검증

- logger 시작 summary에서 첨부 113개가 모두 구독 성공했는지 확인한다.
- 첨부 10개 type의 import 실패가 0개인지 확인한다.
- live 실행을 Ctrl-C로 끝낸 뒤 `soccer_ws/logs/topic_log.png` 존재를 확인한다.
- managed bag가 끝나 launch가 종료될 때도 PNG가 생기는지 확인한다.
- 일부 mocap publisher를 의도적으로 멈춰 해당 행만 비는지 확인한다.
- IMU를 계속 발행해 같은 구간의 기준 시계 역할을 하는지 확인한다.
- 실행 전후 `/skeleton_visualizer/markers` rate와 RViz 결과가 같은지 확인한다.
- logger 추가 후 CPU와 RSS가 시각화 진단 자체를 왜곡하지 않는지 측정한다.

## 17. 판독 예시

- 모든 dynamic pose 행이 동시에 비고 IMU는 유지되면 mocap upstream 중단을 우선 의심한다.
- 특정 pose 한 행만 비면 해당 marker/segment의 관측 또는 개별 publisher를 우선 의심한다.
- pose 행은 유지되는데 RViz node가 사라지면 stale, TF, 유효성 검사, marker 경로를 본다.
- pose 점은 유지되지만 실제 좌표가 고정된 경우 이 그림만으로는 정상처럼 보일 수 있다.
- `/tf`만 비고 pose는 유지되면 frame 변환 필요 여부와 RViz fixed frame을 확인한다.
- IMU 전체와 pose 전체가 동시에 비면 네트워크, executor 과부하 또는 공통 upstream을 본다.

## 18. 완료 기준

- 기존 start 명령을 바꾸지 않고 logger가 자동으로 함께 실행된다.
- 정상 종료 후 정확히 `soccer_ws/logs/topic_log.png`가 생성된다.
- 첨부된 113개 Published topic을 타입 누락 없이 구독할 수 있다.
- 실행 중 추가로 나타난 published topic도 최종 N행에 포함된다.
- 모든 행은 공통 monotonic elapsed-time x축을 사용한다.
- 수신 event는 작은 빨간 점만으로 표현되고 gap을 가로지르는 선이 없다.
- IMU, pose, TF와 ROS event 토픽을 한 이미지에서 비교할 수 있다.
- Ctrl-C와 managed bag 정상 종료 모두에서 plot 저장이 수행된다.
- 기존 RViz config, graph, pose 처리와 MarkerArray 출력에는 기능 변경이 없다.

이번 수정의 성공 기준은 RViz를 더 예쁘게 만드는 것이 아니라, 같은 실행 구간에서 각 토픽의 실제 수신 연속성을 한눈에 비교할 수 있는 종료 후 증거를 남기는 것이다.
