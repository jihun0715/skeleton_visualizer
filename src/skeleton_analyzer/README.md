# skeleton_analyzer

ROS 2 bag에 기록된 Body pose 토픽의 **시간적 연속성**을 일괄 분석합니다.
bag 재생, ROS 구독, RViz 실행 없이 저장된 메시지를 직접 읽습니다.
`skeleton_visualizer`와 `imu_visualizer`의 코드·설정·실행 방식은 변경하지 않습니다.

## 실행

Ubuntu의 기존 ROS 2 환경을 source한 상태에서, `soccer_ws` 기준으로 실행합니다.
새 패키지 추가 후 최초 한 번은 기존 통합 빌드가 필요합니다.

```bash
./scripts/build.sh
```

`src/skeleton_analyzer/config/analyzer.yaml`을 수정합니다.

```yaml
bag_root: "/home/inhautd/Documents/mocap_bags"
input_position_unit: millimeter
```

- `bag_root`: bag들이 들어 있는 최상위 디렉토리. 그 자체가 하나의 bag 디렉토리여도 됩니다.
- `input_position_unit`: `millimeter` 또는 `meter`. 현재 skeleton_visualizer와 같은 기본값은 `millimeter`입니다.
- 단위는 자동 추측하지 않습니다. 이미 m 좌표인 bag에 millimeter를 지정하면 그림이 1/1000로 작아집니다.
- 출력 좌표는 항상 m입니다. 단위 설정은 정상 비율/Hz 계산에 영향을 주지 않습니다.
- 상대 경로는 현재 셸 위치가 아니라 **analyzer.yaml이 있는 디렉토리** 기준입니다. `~`도 지원합니다.
- 하나의 bag_root 아래 bag들은 같은 모캡 원점·축·입력 단위를 사용해야 합니다. TF 변환은 하지 않습니다.

이후 실행에는 인자가 필요하지 않습니다.

```bash
./scripts/analyze_skeleton.sh
```

스크립트가 source config를 직접 전달하므로 경로·단위 변경 후 재빌드는 필요 없습니다.
외부 위치에서 스크립트의 절대 경로로 실행해도 config/출력 위치는 동일합니다.

## 대상과 읽기 방식

- 하위 디렉토리의 `metadata.yaml` 하나를 하나의 논리적 bag으로 취급합니다.
- 분할 저장된 `xxx_0.db3`, `xxx_1.db3` 등을 중복 분석하지 않습니다.
- metadata 밖의 단독 `.db3`, `.mcap`도 읽습니다. metadata 없는 split 조각은 각각 독립 bag으로 취급됩니다.
- 심볼릭 링크 디렉토리/파일을 따라가지는 않습니다.
- SQLite3와 MCAP을 지원합니다. MCAP 내부 chunk 압축은 MCAP storage가 처리합니다.
- rosbag2의 별도 `file`/`message` 압축 모드는 원본에 압축 해제 파일을 쓰지 않도록 명시적으로 거부합니다.
  이런 bag은 원본을 보존한 별도의 비압축 사본으로 분석해야 합니다.
- 이름이 `/Body0_dynamic_Trunk/pose`, `/Body12_static_LHand/pose`,
  `/vrpn_mocap/Body1_dynamic_L_UpperArm/pose` 형태인 모든 Body 번호를 자동 인식합니다.
- `Head/Neck`처럼 부위 이름에 `/`가 있는 기존 토픽도 인식합니다.
- `Body0_Trunk/pose`, `Body0/pose` 같은 모드 미표기 이름은 `unspecified` 그룹입니다.
- `geometry_msgs/msg/PoseStamped`만 대상으로 하며, 다른 타입은 경고와 함께 제외합니다.
- namespace / Body 번호 / dynamic·static으로 그룹을 구분하고, bag마다 **기록 메시지가 가장 많은 활성 그룹 하나만** 분석합니다.
- 예를 들어 Body1 dynamic bag이면 미수신 Body0 static/dynamic, Body1 static을 0% 행으로 출력하지 않습니다.
- 여러 그룹이 활성인 경우 메시지 수가 가장 많은 그룹을 선택했다는 경고를 남깁니다. 동률이면 그룹명 사전순입니다.
- 선택된 그룹명은 터미널과 각 PNG에 표시합니다. 사용자가 새 config 항목을 지정할 필요는 없습니다.
- IMU, `/clock`, TF, RViz marker 등은 분석하지 않습니다.
- 시간 기준은 **bag 저장 시각(receive timestamp)**입니다. `header.stamp`나 재생 PC 수신 시각은 사용하지 않습니다.
- 원본 bag을 재생·수정·재색인하지 않으며, Trunk만 역직렬화해 위치를 읽습니다.
- 한 번에 한 bag의 타임스탬프만 메모리에 유지합니다. 원본 메시지 payload는 누적 저장하지 않습니다.

## 정상 Hz와 정상 비율

토픽별로 아래 절차를 적용합니다.

1. 기록 시각을 정렬하고 같은 timestamp는 계산에서 한 번만 사용합니다. 원래 메시지 수와 중복/역순 횟수도 보고합니다.
2. 양수인 메시지 간격들을 로그 간격 histogram으로 묶고 가장 밀집한 구간의 중앙값을 정상 주기 `T`로 추정합니다.
3. 최소 5개 간격과 전체 간격의 15% 이상 지지가 있어야 주기를 채택합니다. `normal_hz = 1/T`입니다.
4. 지지 비중 `rate_support`가 50% 미만이면 `low_rate_support`로 경고합니다.
5. 이웃 메시지 간격 `dt > 1.5 × T`이면 끊김으로 분류합니다. 작은 시간 지터는 공백으로 세지 않습니다.
6. 그때 누락 시간은 `dt - T`, 누락 구간은 `[이전 시각 + T, 다음 시각)`입니다.
7. 토픽별 분석 구간은 **그 토픽의 첫 메시지부터 마지막 메시지까지**입니다.
8. 첫 메시지 이전·마지막 메시지 이후는 분자와 분모에서 모두 제외하며, 시작/끝 공백 사건도 만들지 않습니다.
9. `정상 비율 = 100 × (토픽 분석 구간 길이 − 내부 누락 시간 합) / 토픽 분석 구간 길이`입니다.

예: 첫 메시지부터 마지막 메시지까지 10초이고, 그 중간에 1초의 기대 메시지가 빠지면 정상 비율은 90%입니다.
bag 자체가 더 길어도 앞뒤 여백 때문에 비율이 낮아지지 않습니다. 앞뒤만 비어 있고 내부가 연속이면 100%입니다.

- 선택 그룹 내에서도 한 번도 수신되지 않은 토픽은 분석 구간이 없으므로 `no_messages`, 비율은 `N/A`입니다.
- 표본 부족/안정 주기 부재는 `insufficient_samples`/`unstable_rate`, 비율은 `N/A`입니다.
- 길이 0인 bag의 비율도 `N/A`입니다.
- bag metadata에조차 없는 토픽이 원래 존재했어야 하는지는 추론하지 않습니다.
- `normal_percent`는 끊김 없는 시간 비율이지, 패킷 수신율·자세 정확도·실제 카메라 관측률이 아닙니다.
- 전 구간에서 규칙적으로 매 두 번째 프레임이 빠진 경우는 실제 발행 Hz가 절반인 경우와 구별할 수 없습니다.
  샘플 지터/기록 병목/발행 주파수 변경이 심하면 추정값과 `rate_support`를 함께 확인하세요.

### Body / bag 요약의 의미

- `mean_normal_percent`: 판정 가능한 토픽별 정상 비율의 산술평균.
- `all_scored_topics_normal_percent`: 판정 가능한 토픽들이 **공통으로 기록된 시간 구간** 안에서 모두 정상인 시간 비율.
- `scored_topics`와 `unscored_topics`를 함께 기록해 일부 토픽만으로 계산한 평균을 구별합니다.
- 선택하지 않은 그룹은 점수와 이미지 행을 만들지 않습니다.
- 선택 그룹 내 미수신/판정 불가 토픽은 N/A로 명시하고 평균·동시 정상 비율에서 제외합니다.
- bag 평균은 선택 그룹의 판정 가능한 토픽별 정상 비율에 같은 가중치를 둡니다.
- 각 토픽의 분석 구간이 다를 수 있으며, JSON에 각 구간 시작·끝·길이를 남깁니다.

## 통합 위치 지도

모든 bag을 `dropout_map.png` 한 장에 겹칩니다. 모캡 XY 좌표를 그대로 사용하며 배경 경기장 도면은 없습니다.
왼쪽은 **초록색 정상 위치 + 옅은 빨간 끊김 위치**, 오른쪽은 **방문시간 대비 끊김 비율**입니다.

- 같은 Body 그룹에서 관절 공백들이 겹치거나 맞닿으면 **한 끊김 사건**으로 합칩니다.
- 사건 시작 시각 직전/동시의 동일 Body·모드·namespace Trunk x,y에 점 하나를 찍습니다.
- Trunk가 계속 보이면 옅은 빨간 점(`trunk_near_onset`)입니다. 빨간 점 alpha는 기존 0.45에서 0.18로 줄였습니다.
- Trunk 자체도 끊겼다면 마지막 관측 위치를 옅은 빨간 ×(`last_before_trunk_gap`)로 표시합니다.
- 초록색 점은 판정 가능한 토픽들이 모두 정상인 위치입니다. 25cm 구역별로 정상 위치의 시간가중 평균을 한 점으로 표시합니다.
- 채택하는 Trunk 표본은 사건 시작보다 `1.5 × Trunk 정상 주기` 이내로 가까워야 합니다.
- 오래된 좌표, 없는 Trunk, Trunk 주기 미상, 읽을 수 없는 좌표, NaN/Inf 좌표는 사용하지 않습니다.
- 한 bag 내 Trunk의 `frame_id`가 바뀌면 그 그룹의 사건 위치를 표시하지 않습니다.
- 위치가 없는 사건은 `unlocated`로 개수/JSON에 남깁니다. (0,0) 등 임의 위치로 찍지 않습니다.
- 한 번도 안 온 토픽과 주기 판정 불가 토픽은 끊김 발생 시점을 알 수 없어 위치 사건에서 제외합니다.
- 점은 **끊김 시작 부근의 위치**입니다. 실제로 보이지 않던 동안 이동한 경로는 알 수 없으므로 보간하지 않습니다.
- 왼쪽 빨간 점 개수만으로 실패 확률을 판단하지 않습니다. 자주 지나간 효과는 오른쪽 비율 지도를 함께 보고 구분합니다.
- 서로 다른 bag의 좌표 원점·축이 같다는 사용자 전제를 따릅니다. `frame_id` 문자열이 같아도 실제 좌표 정합을 증명하지는 않습니다.

### 오른쪽: 방문시간 보정 지도

- 고정 25cm × 25cm 구역마다 `끊김 시간 / (정상 시간 + 끊김 시간)`을 색으로 표시합니다. 초록 0%, 빨강 100%입니다.
- 여기서 끊김은 판정 가능한 토픽 중 하나 이상이 내부 공백에 들어간 경우입니다. 관절 수만큼 중복 합산하지 않습니다.
- 평가 구간은 판정 가능한 토픽들의 첫~마지막 수신 구간이 서로 겹치는 부분입니다.
- 메시지 개수가 아니라 **시간(초)**으로 누적하므로 bag의 Hz나 해당 지점의 방문량 차이를 보정합니다.
- 여러 bag은 정상/끊김 시간을 먼저 합친 뒤 비율을 냅니다. bag별 퍼센트를 단순 평균하지 않습니다.
- 현재 Trunk 위치를 다음 표본까지 짧게 유지하여 시간에 대응시킵니다. 다음 표본까지 간격이 `1.5T`보다 크면 `T`까지만 대응시킵니다.
- **Trunk 자체가 안 보이는 긴 공백은 위치를 알 수 없으므로 오른쪽 분모·분자에서 모두 제외**합니다.
  이 시간을 정상으로 처리하지 않으며, 그림 위에 위치 미상 시간을 표시하고 왼쪽에는 직전 위치 ×를 남깁니다.
- 따라서 오른쪽 수치는 ‘위치를 알 수 있었던 시간 중 끊김 비율’이며, 카메라 전체의 절대 실패 확률을 뜻하지 않습니다.

## 토픽 시간 로그 이미지

- bag마다 `topic_logs/0001_<bag이름>_topic_log.png`를 생성합니다. 번호로 같은 이름의 bag도 구분합니다.
- 활성 그룹 하나의 토픽들을 **1열 N행**으로 배치하고 가로축을 공유합니다.
- 실제 메시지 기록 시각에 작은 빨간 점을 찍고, 각 행 오른쪽에 정상 비율·추정 Hz·내부 공백 횟수를 표시합니다.
- 전체 가로축은 선택 그룹의 첫 메시지~마지막 메시지 구간으로 자릅니다.
- 각 토픽의 앞뒤 제외 구간은 회색, 내부 미수신은 빈 구간입니다. 점 사이를 선으로 연결하지 않습니다.
- 많은 메시지는 PNG 픽셀 해상도 단위로만 줄여 그리며, 수치 계산에는 원본 시각 전체를 사용합니다.

## 저장 결과

매 실행마다 `soccer_ws/logs/skeleton_analyzer/YYYYMMDD_HHMMSS_ffffff/`를 새로 만들어 이전 결과를 보존합니다.

| 파일 | 내용 |
| --- | --- |
| `summary.png` | bag별 선택 그룹과 정상 비율 요약 이미지 (60개 초과 시 후속 페이지 추가) |
| `topic_logs/*_topic_log.png` | bag별 활성 그룹 토픽의 수신 시간점·정상 비율·Hz |
| `dropout_map.png` | 모든 bag의 정상/끊김 위치와 방문시간 보정 비율 지도 |
| `report.json` | 상세 수치, 내부 공백, 위치, 경고, 설정, 계산 기준 (schema version 2) |

**새 실행에서는 CSV를 생성하지 않습니다.** 이전 실행의 CSV/이미지는 삭제하지 않습니다.
이미지의 N/A와 JSON의 null은 0이 아니라 판정/위치 정보 없음입니다.
JSON의 `start_s`, `end_s`는 bag 시작 기준 초이며, 이미지 가로축 0은 선택 그룹의 첫 메시지 시각입니다.
손상되거나 누락된 split 파일이 있는 bag은 실패로 기록하고 다음 bag을 계속 분석합니다.
전체 성공은 종료 코드 0, 일부 bag 실패는 1, 설정/환경/출력 오류는 2입니다.
Ctrl+C 시 현재 bag은 실패로 표시하고 완료된 bag까지 저장하며 130으로 종료합니다.

## 의존성과 검증

ROS 2 Jazzy API 기준입니다. `package.xml`에 필요한 ROS/Python 의존성을 선언했습니다.
필요한 경우 Ubuntu에서 기존 방식으로 의존성을 준비한 뒤 통합 빌드하세요.

```bash
rosdep install --from-paths src --ignore-src -r -y
./scripts/build.sh
colcon test --packages-select skeleton_analyzer --event-handlers console_direct+
colcon test-result --verbose
```

ROS 없는 환경에서도 NumPy/Matplotlib이 있으면 계산·보고서 테스트를 실행할 수 있습니다.
PyYAML/ROS가 없으면 해당 통합 테스트만 skip합니다. 테스트를 위해 ROS나 Docker를 설치할 필요는 없습니다.

```bash
PYTHONPATH=src/skeleton_analyzer python3 -m unittest discover -s src/skeleton_analyzer/test -v
```

`test_rosbag_integration.py`는 Ubuntu ROS 환경에서 임시 SQLite3/MCAP bag을 생성해 실제 읽기,
알려진 누락 비율, 위치, 원본 파일 변경 없음까지 검사합니다.
읽기 API 근거: [rosbag2 Jazzy Python reader](https://github.com/ros2/rosbag2/blob/jazzy/rosbag2_py/src/rosbag2_py/_reader.cpp).
