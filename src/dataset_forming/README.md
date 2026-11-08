# dataset_forming

ROS 2 bag 디렉터리를 재귀적으로 읽어 **IMU 4개 → mocap posture** 학습용 `.npz`를
만듭니다. ROS 재생, ROS master/node 또는 PyTorch 없이 Python으로 직접 읽습니다.
Humble/Jazzy metadata v8/v9, sqlite3/MCAP 입력은 `rosbags` reader를 사용합니다.
score/action head나 모델 학습은 포함하지 않습니다.

## 실행

기존 bag 변환용 `~/.venvs/rosbag-convert`에 rosbags/numpy가 있으면 바로 실행합니다.

```bash
cd ~/Documents/soccer_proj/soccer_ws
./scripts/form_dataset.sh ~/Documents/soccer_proj/Soccer_Mocap
```

새 환경이 필요할 때:

```bash
python3 -m venv ~/.venvs/rosbag-convert
~/.venvs/rosbag-convert/bin/python -m pip install 'numpy>=1.23' 'rosbags>=0.10.11,<0.12'
```

wrapper는 활성 virtualenv가 있으면 `python3`, 없으면 기존 rosbag-convert Python을
사용합니다. `DATASET_FORMING_PYTHON=/path/to/python`으로 명시할 수 있습니다.
기본 설정은 `src/dataset_forming/config/default.json`이며 수정 후 재빌드는 필요 없습니다.
ROS 환경의 Python에도 pip 의존성을 설치했다면 colcon 빌드 후 다음 entry point도 같습니다.

```bash
ros2 run dataset_forming form_dataset /path/to/Soccer_Mocap --output /path/to/soccer_ws/dataset
```

옵션 예:

```bash
./scripts/form_dataset.sh /data/Soccer_Mocap --rate 50 --window-seconds 1 --stride-frames 1
./scripts/form_dataset.sh /data/Soccer_Mocap --config /path/to/calibrated.json
./scripts/form_dataset.sh /data/Soccer_Mocap --mocap-group /vrpn_mocap/Body1_static
./scripts/form_dataset.sh /data/Soccer_Mocap --overwrite
```

## 출력과 파일명

기본 출력: `soccer_ws/dataset/`. 입력 최상위 폴더부터 **bag 폴더까지의 디렉터리 구조를
그대로 복제**하고, 각 bag 폴더 안에 NPZ와 `manifest.json`을 저장합니다.

```text
입력: Soccer_Mocap/accel-decel/100/rosbag2_2026_10_23-10_33_00_humble/
출력:
dataset/
├── Soccer_Mocap/
│   └── accel-decel/
│       └── 100/
│           └── rosbag2_2026_10_23-10_33_00_humble/
│               ├── Soccer_Mocap__accel-decel__100__take001__window00000.npz
│               └── manifest.json
└── Soccer_Mocap__report.json
```

디렉터리 이름은 원본 그대로 사용합니다. NPZ 파일명은 기존 경로 기반 이름을 유지하며,
파일명 구분자는 `__`입니다. 구분자와 혼동되는 연속/양끝 `_` 및 공백/특수문자는
percent encoding으로 보존하므로 서로 다른 디렉터리가 같은 파일명으로 합쳐지지 않습니다. 긴 경로는 뒤에
경로 hash를 붙여 줄이며, 전체 원본 경로는 NPZ 및 JSON에 남습니다.
같은 부모 아래 여러 bag이 있으면 bag 이름 정렬 순서로 `take001`, `take002`를 붙입니다.
추후 bag 추가로 번호가 바뀌어도 입력/설정이 같은 기존 bag은 완료 manifest를 재사용합니다.
`--overwrite`로 다시 만들면 해당 bag 폴더의 이전 take 번호 파일도 정리합니다.
root 자체가 bag이면 `dataset/<bag 폴더명>/`에 저장하고, NPZ 이름에는 그 부모 이름을 사용합니다.
`windowNNNNN`은 검사한 시작점의 번호입니다. 탈락한 구간 때문에 번호가 건너뛸 수 있습니다.
NPZ의 `metadata_json.start_frame`에 공통 시간축 기준 시작 프레임도 기록합니다.
보고서와 manifest의 `files`, `manifest`, `output_relative`는 모두 `dataset/` 기준 상대 경로입니다.
학습 파일을 검색할 때는 `Path('dataset/Soccer_Mocap').rglob('*.npz')`처럼 재귀 검색합니다.

새 구조는 재실행부터 적용됩니다. 이전 버전이 `dataset/` 바로 아래에 만든 평면 결과는
자동 이동·삭제하지 않습니다. 기존 결과가 함께 있다면 학습 입력은 새 `dataset/Soccer_Mocap/`
하위로 지정하여 같은 데이터가 중복되지 않도록 합니다.

- split bag은 `metadata.yaml` 하나당 한 번 처리합니다. metadata 없는 독립 DB는 검색하지 않습니다.
- 같은 부모에 원본과 대응하는 `_humble`이 함께 있으면 기본적으로 `_humble`만 처리합니다.
  `prefer_humble: false`이면 원본을 우선합니다. 제외 목록은 report에 기록합니다.
- 하나가 실패해도 다음 bag으로 진행합니다. 실패 또는 전체 window 0개면 종료 코드는 1입니다.
- 동일 입력/설정으로 완료된 bag은 재실행 시 건너뜁니다. 변경 시 `--overwrite`가 필요합니다.
- bag별 JSON이 완료 marker입니다. NPZ만 남은 중단 결과는 재사용하지 않습니다.
- 원본 bag은 읽기 전용입니다. output에 임시 staging 후 파일을 교체합니다.
- 동시에 같은 output에 쓰지 않도록 lock을 사용합니다. 프로세스 강제 종료 후에는 다른
  변환 프로세스가 없는지 확인한 뒤 `.dataset_forming.lock`을 수동 제거할 수 있습니다.

## IMU 및 mocap 자동 선택

고정 입력 순서:

| index | topic | 위치 |
|---|---|---|
| 0 | `/ebimu/imu_1/data` | 왼허벅지 LThigh |
| 1 | `/ebimu/imu_2/data` | 오른허벅지 RThigh |
| 2 | `/ebimu/imu_3/data` | 왼정강이 LShank |
| 3 | `/ebimu/imu_4/data` | 오른정강이 RShank |

이 네 센서 외의 IMU는 학습 입력에 포함하지 않습니다. 원본 bag에 있는 다른 센서는 그대로입니다.

`Body0`, `Body1` 등 Body 번호, `static`/`dynamic`, namespace 유무를 자동 인식합니다.
`LThigh`/`L_Thigh`, `Head/Neck`/`Head_Neck`를 같은 이름으로 정규화합니다.
기본 target은 순서가 고정된 15개 **segment 원점**입니다.

```text
Pelvis, Trunk, HeadNeck,
LUpperArm, LForearm, LHand, RUpperArm, RForearm, RHand,
LThigh, LShank, LFoot, RThigh, RShank, RFoot
```

`PelvisWRTLab`, `TrunkWRTLab`, 개별 marker, Knee/Ankle joint 토픽은 섞지 않습니다.
설정의 `target_segments`로 이 목록의 부분집합을 고를 수 있지만 Pelvis는 필수입니다.

선택 순서는 **필수 segment 전체 존재 → 시간 겹침/유효성 확인 → 온전한 window 수 →
유효 frame 수 → 동률일 때 dynamic → 그룹 이름 순**입니다. 후보별 결과를 JSON에 남깁니다.
서로 다른 Body나 static/dynamic을 섞어 누락 segment를 메우지 않습니다.
여러 사람이 동시에 유효하면 신호만으로 IMU 착용자의 신원을 보장할 수 없으므로
`--mocap-group`으로 고정할 수 있습니다.

`static`은 여기서는 upstream mocap 객체/모델의 이름 일부입니다. ROS `/tf_static`이나
정지 자세라는 보장은 없습니다. 첨부된 bag은 static에 400~523개, dynamic에 0개가 있어
static이 선택됩니다. 왜 그 이름으로 녹화했는지는 NOKOV 설정/수집 코드를 확인해야 합니다.

## 동기화, 누락, 단위

- 기본 50Hz, 1초 = 50 frames. 모든 stream의 공통 시간 구간만 사용합니다.
- 기본 `stride_frames: 1`로 시작점을 한 프레임(50Hz에서 0.02초)씩 옮겨 **모든 후보를
  끝까지 검사**합니다. 첫 window가 탈락해도 계속 탐색합니다. 유효한 슬라이딩 window는
  모두 저장하므로 서로 겹치며, 비중첩 방식보다 파일 수와 저장 용량이 증가합니다.
  50Hz·1초 설정에서 이전의 비중첩 동작은 `--stride-frames 50`으로 지정할 수 있습니다.
  다만 큰 stride는 경계에 걸친 유효 구간을 놓칠 수 있습니다.
- 기본 시간 기준은 bag 기록 시각(`recorded`)입니다. 같은 시계의 수신 시각이라는 장점이
  있지만 IMU/mocap 장치 지연을 제거하는 hardware synchronization은 아닙니다.
  원본 `header.stamp`의 0/역행, 수신 시각과의 median 차이를 JSON에 기록합니다.
- `time_source: header`는 acquisition clock이 동기화된 것을 확인했을 때 사용합니다.
  이 모드에서 0/역행 timestamp는 오류입니다. stream별 혼합 fallback은 하지 않습니다.
- `imu_time_offset_seconds`, `mocap_time_offset_seconds`는 해당 시간에 **더하는** 보정값입니다.
- 가속도/각속도/위치는 선형 보간, orientation은 정규화된 quaternion의 shortest-path SLERP입니다.
  시간 밖으로 외삽하지 않고, 동일 시각의 중복 메시지는 마지막 값을 사용합니다.
- `max_gap_seconds` 기본 0.1초. 긴 gap이나 NaN/무효 quaternion을 가로지르는 값은 무효입니다.
  기본적으로 IMU 가속도/orientation/gyro의 covariance `-1` 표시는 무시하고 실제 수치로
  검사합니다. covariance 표시를 따르려면 JSON 설정에서 `ignore_imu_covariance: false`로 바꿉니다.
- 4 IMU의 로컬 가속도·각속도와 전체 target 위치가 50 frames 모두 유효한 window를 저장합니다.
  IMU orientation은 별도 mask로 보존하며, 무효 orientation 때문에 다른 입력까지 버리지 않습니다. 끊긴 유효 구간을
  이어 붙이지 않으며, 남은 프레임이 window 길이보다 적은 시작점에는 padding하지 않습니다. 임계값을 크게 바꾸면
  긴 dropout을 가짜 움직임으로 메울 수 있으므로 gap 보고서를 먼저 확인합니다.
- mocap quaternion은 보존하지만 XYZ target의 필수 조건은 아닙니다. 무효 rotation은
  `mocap_orientation_valid`로 표시합니다. `posture_estimator`는 이 mask가 true인 방향 GT만 학습합니다.
  gyro는 schema 2부터 필수 입력이며, 무효 gyro를 포함한 window는 저장하지 않습니다.
- 한 stream의 frame_id 변경, mocap segment 사이의 frame_id 불일치는 해당 그룹을 제외합니다.
  TF 자동 추론/적용은 하지 않습니다. 같은 frame 문자열이 실제 calibration을 증명하지는 않습니다.
- 기본 mocap 위치 단위는 기존 visualizer 설정과 같은 mm이며 m로 변환합니다. 실제 센서 단위를
  확인하여 `mocap_position_unit`을 바꾸세요. gyro는 ROS 표준 rad/s 값을 그대로 보존합니다.
- 저역통과 필터/AMASS 데이터 생성/SMPL fitting은 수행하지 않습니다. sampling rate와
  필터링은 실제 수집 주기 및 스포츠 동작의 대역폭에 맞춰 별도 검증해야 합니다.

### 0 windows 진단

0개일 때는 공통 시간 길이, 유효 프레임 수, 가장 긴 연속 유효 구간, 검사 시작점 수를
터미널에 출력합니다. 무효 프레임이 많은 필수 토픽 상위 5개에 대해 gap 초과/값 무효/범위 밖
횟수도 표시합니다. 전체 목록은 bag별 JSON의 `selection.invalid_sources`에서 확인합니다.
`topic_diagnostics`에는 원본 메시지의 무효 quaternion 수와 IMU covariance `-1` 횟수도 남습니다.
`invalid_vector_samples`와 `invalid_quaternion_samples`는 covariance 적용 전 원본 수치 기준입니다.
covariance가 `-1`로 표시된 원본 메시지 수는 `unavailable_acceleration_count`,
`unavailable_orientation_count`, `unavailable_gyro_count`로 별도 확인합니다.

시작점을 빠짐없이 검사해도 연속 50개의 유효 프레임이 없으면 1초 window는 생성되지 않습니다.
이전 결과를 다시 검사할 때는 `--overwrite`를 사용하세요.

### 수치가 있지만 IMU covariance가 -1인 bag

확인한 EBIMU 메시지에는 유한한 가속도와 단위 길이에 가까운 quaternion이 있지만 두
covariance의 첫 값은 `-1`이었습니다. 이 데이터셋에 맞춰 기본 실행에서는 해당 표시를
무시합니다. 별도 covariance 옵션 없이 window 길이만 지정하면 됩니다.

```bash
./scripts/form_dataset.sh /data/Soccer_Mocap \
  --window-seconds 1
```

JSON 설정의 기본값은 `ignore_imu_covariance: true`이며, 기존 `--ignore-imu-covariance`
옵션도 계속 지원합니다. 이전 설정으로 생성한 결과를 재생성하려면 `--overwrite`를 추가합니다. 이 설정은
선택된 4개 IMU의 covariance `-1` 표시만 무시합니다. NaN/Inf, 0 quaternion, 긴 시간 gap,
mocap 위치의 유효성 검사는 유지합니다. 측정 정확도나 시간 동기화를 보증하는 옵션은 아닙니다.
적용 여부는 터미널, bag별 JSON, 각 NPZ의 `metadata_json.config`에 기록됩니다.

### IMU 좌표계와 중력: 추측해서 보정하지 않음

`acc_sensor`는 ROS Imu에 기록된 sensor-local 가속도에 `imu_acc_scale_to_mps2`를 곱한 값입니다.
**새 입력 `x`는 이 로컬 가속도를 그대로 사용**하며, orientation으로 회전시키지 않습니다.
`gyro`도 sensor-local rad/s입니다. `imu_quat`는 ROS xyzw의 sensor → reference 회전을 가정합니다.
`R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` 규칙으로 roll/pitch/yaw를 한 번 변환해 저장합니다.

`imu_reference_to_mocap`과 `gravity_vector`는 기존 `ori`, `acc` 보관 배열에만 적용합니다.
입력 `x`, `imu_rpy`, trunk GT에는 사용하지 않습니다. 별도 보관한 `acc`를 새 학습 입력으로 넣지 않습니다.
Reference Z가 수직축이고 회전 방향이 이 규칙과 일치하면 yaw 제외 후 기울기는 heading에 불변입니다.
ROS 발행 코드의 축 변환과 센서 motion offset 적용 여부는 이 변환기가 추정하지 않습니다.
특히 `linear_acceleration`이라는 필드명만으로 중력이 포함됐는지/제거됐는지는 판단하지 않습니다.

Trunk GT는 mocap world z=0을 바닥으로 하여 `[Trunk_world_z, vx_body, vy_body, vz_body]`로 저장합니다.
속도는 **world 위치를 미분한 뒤** Trunk orientation의 역회전으로 몸통 좌표계에 옮깁니다.
Bag 전체의 연속 유효 위치 구간에서 중앙 차분(양끝은 단측 차분)을 수행한 뒤 윈도우로 자릅니다.
겹치는 윈도우에서 같은 timestamp의 GT가 동일합니다. 결측 위치를 가로질러 미분하지 않습니다.
Trunk orientation이 무효이면 속도 mask만 false이고 위치가 유효한 높이 GT는 유지합니다.
`target_segments`에 Trunk가 없으면 이 head의 GT mask는 모두 false입니다.

## NPZ 계약

`np.load(path, allow_pickle=False)`로 읽습니다. 모든 배열은 numeric/bool/unicode이며
pickle object는 없습니다. `T=50`, `J=15`가 기본이며 현재 schema_version은 **3**입니다.
이전 schema 1/2의 48/60열 NPZ는 원본 bag에서 `--overwrite`로 재생성해야 합니다.
학습 중 변환은 하지 않으며, 두 입력 모드가 같은 36열 NPZ를 사용합니다.

| key | shape / dtype | 내용 |
|---|---|---|
| `x` | `[T,36]` float32 | 센서별 `[ax,ay,az]/feature_acc_divisor`, `[gx,gy,gz]` rad/s, `[roll,pitch,yaw]` rad의 9열씩 |
| `y` | `[T,J*3]` float32 | Pelvis 원점을 뺀 segment XYZ, meter |
| `acc`, `ori` | `[T,4,3]`, `[T,4,3,3]` float32 | 기존 reference 변환 보관 배열; 새 `x` 생성에는 사용하지 않음 |
| `imu_rpy`, `imu_orientation_valid` | `[T,4,3]` float32, `[T,4]` bool | reference 기준 ZYX Euler(rad) 및 orientation 유효 mask |
| `trunk_motion`, `trunk_motion_valid` | `[T,4]` float32 / bool | 높이(m), 몸통 vx/vy/vz(m/s) 및 성분별 유효 mask |
| `acc_sensor`, `imu_quat` | `[T,4,3]`, `[T,4,4]` float32 | resample된 sensor 가속도와 원 reference quaternion |
| `gyro`, `gyro_valid` | `[T,4,3]`, `[T,4]` | sensor-local rad/s 및 유효 mask; 저장 window는 모두 true |
| `mocap_pos`, `mocap_quat` | `[T,J,3]`, `[T,J,4]` float32 | 측정 원점 위치 및 xyzw orientation |
| `pose`, `root_pos` | `[T,J,3]`, `[T,3]` float32 | root-relative target, 원 Pelvis 위치 |
| `imu_valid`, `mocap_valid` | `[T,4]`, `[T,J]` bool | 로컬 가속도/모캡 위치 mask; 저장 window에서는 모두 true |
| `mocap_orientation_valid` | `[T,J]` bool | orientation 유효 여부 |
| `time_ns`, `time` | `[T]` int64 / float64 | 선택 시간축의 절대 ns / bag 공통구간 시작 대비 초 |
| `imu_names`, `segment_names` | `[4]`, `[J]` unicode | 고정 순서 |
| `sample_rate_hz` | scalar | 출력 주파수 |
| `metadata_json` | unicode scalar | 원본 경로, 시간 범위, 선택 그룹, 적용 설정 등 |

`mocap_pos`는 해부학적 관절 중심이 아닌 segment 원점입니다. 따라서 `y`로 학습한 모델은
해당 원점의 자세를 예측합니다. 관절 중심 GT가 필요하면 upstream anatomical model을
사용한 별도 변환이 필요하며, 이름만 바꿔 관절 정답으로 취급하지 않습니다.
`mocap_quat`는 원 mocap quaternion을 보간하여 보존합니다. `posture_estimator`에서 방향까지
학습하려면 이 값이 segment 로컬 → mocap/world 회전이어야 하며, 부모 기준 상대 회전이면
upstream에서 world 기준으로 바꿔야 합니다.

```python
import json
import numpy as np
import torch

with np.load('dataset/example.npz', allow_pickle=False) as data:
    stored = data['x']  # [50,36], 항상 전체 값 저장
    keep = [9 * sensor + c for sensor in range(4) for c in range(8)]  # yaw 4열 제외
    x = torch.from_numpy(stored[:, keep].copy())  # [50,32], orientation 전체 제외는 range(6)
    y = torch.from_numpy(data['y'].copy())  # [50, 45]
    metadata = json.loads(str(data['metadata_json']))
```

IMUPoser의 출력층을 `3 * J`로 바꾸면 XYZ 회귀에 사용할 수 있습니다. train/validation/test는
**피험자 또는 trial 단위**로 먼저 나누고 각 bag에서 나온 window 전체를 같은 split에 넣으세요.
피험자 번호는 폴더 숫자에서 임의 추정하지 않습니다. 실제 피험자 정보로 별도 split을 구성합니다.

## 검증

```bash
PYTHONPATH=src/dataset_forming ~/.venvs/rosbag-convert/bin/python -m unittest discover -s src/dataset_forming/test -v
```

단위 테스트와 실제 CDR 메시지를 저장한 합성 sqlite3 v8/v9·MCAP bag 통합 테스트를 포함합니다.
첫 window가 무효여도 뒤의 유효 구간을 저장하는지, 끝의 마지막 시작점까지 검사하는지,
0개일 때 원인 토픽이 출력되는지도 검증합니다.
실제 측정 bag의 품질/물리적 calibration 검증은 별도로 필요합니다.
