# dataset_interpolate

9개 IMU와 모캡을 기록한 ROS 2 bag에서 부위별 자세 공백을 복원하는 오프라인 패키지다. 촬영 한 회를 **연속 NPZ 하나**로 저장하고, 그중 깨끗한 1초 윈도우로 학습한다. 복원 시에는 IMU를 1초씩 겹쳐 읽어 전체 시각의 예측을 합친다. 결측이 여러 윈도우에 걸쳐도 해당 부위가 실제로 사라지고 다시 관측된 양끝에서 한 번 보정한다.

## 설치

`soccer_ws/src/dataset_interpolate`에서 Python 3.11 이상의 가상환경을 만든다. 아래 명령은 같은 셸에서 순서대로 실행한다. bag 입출력은 `rosbags`를 사용하므로 ROS 노드를 실행할 필요가 없다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m dataset_interpolate --help
```

## 전체 실행 예시

아래의 `/data/soccer`, `S01`, `S02`, `S03`, `kick_01`은 **사용법을 위한 경로 예시**다. 실제 데이터 루트와 촬영 디렉터리 이름으로 바꾼다. 예시는 서로 다른 피험자의 촬영을 각각 학습·검증·시험에 사용한다.

```bash
DATA=/data/soccer

# 1. 각 metadata.yaml을 촬영 한 회로 읽고 원본의 상대 경로를 유지한다.
python -m dataset_interpolate convert "$DATA/raw" "$DATA/continuous" --position-unit mm

# 2. 학습·검증용 촬영을 명시한다. best.pt와 training.json을 함께 저장한다.
python -m dataset_interpolate train \
  --train "$DATA/continuous/S01" --val "$DATA/continuous/S02" \
  --output "$DATA/runs/pose_trunk" --epochs 30 --device cpu

# 3. 검증용 정상 모캡을 가려 보간법을 비교한다.
python -m dataset_interpolate evaluate "$DATA/continuous/S02" \
  --checkpoint "$DATA/runs/pose_trunk/best.pt" --split validation \
  --durations 0.1 0.5 1 2 3 --patterns foot leg mixed pelvis all \
  --output "$DATA/validation"

# 4. 선택한 방법으로 복원 NPZ와 새 bag을 한 번에 만든다.
python -m dataset_interpolate restore "$DATA/continuous/S03" \
  --checkpoint "$DATA/runs/pose_trunk/best.pt" --method D --max-gap 3 \
  --output "$DATA/repaired_npz" --bag-output "$DATA/repaired_bags"
```

`--bag-output`을 생략하면 원본 bag 없이 연속 NPZ와 체크포인트만으로 복원한다. 검증에서 결정한 조건을 고정한 후, 시험용 촬영은 `evaluate ... --split test`로 별도로 평가한다. 검증 모드는 학습 bag과의 중복을, 시험 모드는 학습·검증 양쪽과의 중복을 거부한다. 피험자 ID가 양쪽에 기록돼 있으면 ID 중복도 검사한다.

### 변환 전 확인할 항목

- 입력은 `metadata.yaml`을 포함한 SQLite3(.db3) 또는 MCAP ROS 2 bag 디렉터리, 또는 그 상위 디렉터리다. 기본 토픽은 `/ebimu/imu_0/data`부터 `/ebimu/imu_8/data`까지다. 1·2·3·4번의 기본 이름은 `LThigh`, `RThigh`, `LShank`, `RShank`이다. 나머지는 `imu_0`, `imu_5` 등 번호로 표시한다.
- 실제 착용표를 반영하려면 `--sensors sensors.json`으로 **9개씩 같은 순서**의 `imu_topics`와 `imu_names` 문자열 목록을 전달한다. 같은 체크포인트를 적용할 trial들은 이 순서와 샘플링 주파수가 같아야 한다.
- 기본값은 50 Hz, 입력 모캡 위치 mm, 내부 단위 m, quaternion 순서 xyzw다. `--rate`와 `--position-unit {mm,cm,m}`으로 지정할 수 있다. 전역 Z축이 위쪽이고 바닥 z=0이며, 모캡 회전은 세그먼트→전역 방향이라는 전제를 수집 설정과 대조한다.
- 활성 Body 그룹이 여러 개이면 변환 명령이 후보를 표시한다. 착용자의 그룹을 `--group /Body0_dynamic`처럼 지정한다. 각 그룹 안에서만 15개 세그먼트를 찾는다.
- 여러 bag 중 하나만 고르거나 중단된 일괄 변환의 나머지를 처리할 때는 **같은 원본 루트**에 `--only S01/kick_01`을 사용한다. 여러 번 지정할 수 있다. 확인한 피험자 ID는 `--subject-id S01`로 해당 호출의 모든 bag에 기록한다.
- 원본과 동일 녹화의 `_humble` 사본을 함께 보관했다면 학습·평가에는 한쪽만 선택한다. 복사본은 원본 메시지와 시각으로 계산한 bag ID로 식별한다.
- 변환 결과의 `inventory.json`에는 토픽별 메시지 수, 주기, 간격 공백, 무효값, 헤더 시각 이상 등이 들어 있다. 측정된 토픽과 단위를 여기서 먼저 확인한다. IMU covariance의 -1 표시는 기록하고, 채널 유효성은 실제 수치로 판정한다.

### 학습 데이터와 체크포인트

모델은 새 패키지에서 구현한 입력층과 양방향 LSTM을 공유한다. 기본 입력 임베딩·은닉 크기는 각각 512이고 LSTM은 2층이다. `pose_head`는 골반 상대 위치와 yaw를 정규화한 각 부위 회전을, `trunk_head`는 몸통 원점의 전역 높이(m)와 몸통 좌표계 속도(m/s) 3축을 예측한다. 매 프레임의 모델 입력은 9개 IMU다.

- 기본 `--mode none`은 센서 로컬 가속도·각속도 54열이다. 가속도만 30으로 나눈다. `--mode no_yaw`는 roll/pitch를 추가한 72열이다. 복원은 체크포인트에 저장된 모드를 사용한다.
- 기본 학습에서는 1초 내내 선택한 IMU 채널, 모든 표적 위치·회전, 골반/허벅지 좌표 기준, 몸통 정답이 유효해야 한다. 복원한 값은 모델 학습 정답에서 제외한다. 정상 주기 안에서 공통 시간축에 정렬한 값은 사용할 수 있다. `none` 모드에서는 입력 IMU 방향의 유효성이 윈도우 선택에 영향을 주지 않는다.
- `--train-stride`는 학습 윈도우의 시작 간격(프레임)이다. 복원 추론에서는 한 프레임씩 옮긴다. `--mount-degrees`, `--acc-noise`, `--gyro-noise`는 선택적인 학습 증강이며 기본값은 0이다.
- 검증 경로를 생략하면 학습 손실로 체크포인트를 선택한다. 피험자 ID가 없으면 사람이 촬영 목록을 나눠야 한다. 센서 라벨과 촬영 ID를 폴더 이름에서 추측하지 않는다.

### 검증과 복원 방법

평가는 원래 수신한 모캡 표본을 먼저 가리고 시간 정렬과 몸통 정답을 다시 계산한다. `evaluation.json`의 `summary`에는 결측 유형·길이·방법·부위·성분별 실제 복원율, 평균 및 95백분위 오차, 경계 오차와 보류 사유가 들어간다. `cases`에는 개별 구간의 발 최고점·시각 오차 등도 기록한다. `trajectory.png`에는 XYZ 궤적을 원관측과 겹쳐 그린다(가능하면 1초 발 결측). 전신 결측에서는 같은 방위 추정 아래 몸통 속도를 쓴 방법과 골반의 양끝 위치를 선형 보간한 방법도 비교한다.

| 방법 | 해당 부위의 결측 내부를 채우는 값 |
|---|---|
| A | 양끝 관측 사이의 위치 선형 보간과 방향 SLERP. 체크포인트 없이 실행할 수 있다. |
| B | 결측의 ⅓·⅔ 가까이에 있는 모델 예측을 경유하는 구간별 보간 |
| C | 결측 안의 모든 프레임에서 IMU 모델이 예측한 자세 |
| D (기본) | 매 프레임 예측을 사용하고 양끝에서 측정한 위치 오차·회전 차이를 구간 전체에 분배해 보정 |

`--max-gap`은 양쪽 원관측의 시간 차이(초)다. 기본값 3초는 실행 설정이며 실제 정확도 보증값이 아니다. 검증 결과로 값을 선택한다. B~D에는 유효한 입력 윈도우와 전역 좌표 기준이 필요하다. 전신 결측에서는 양끝의 방위를 이용해 몸통 속도를 전역으로 회전하고 수평 이동을 적분한다. 양쪽 관측이 없거나 방위·IMU가 불충분하면 해당 성분을 보류한다. `--max-heading-change-deg`는 방위 보간의 각도 한계이며 양끝 사이에서 한 바퀴 돌았는지는 두 관측만으로 판별할 수 없다.

`--max-position-residual-m`, `--max-rotation-residual-deg`로 모델의 경계 오차 허용치를 정할 수 있다. `--hermite`는 D에서 경계 바깥의 정상 표본으로 속도까지 추정할 수 있을 때 위치·속도 잔차를 3차식으로 보정한다. 오른팔과 왼발의 결측이 겹쳐도 각 세그먼트의 위치와 회전에 독립적인 양끝을 사용한다. 정상 관측은 원래 값으로 유지한다.

부위별 선택은 `restore ... --policy policy.json`으로 적용한다. 아래는 **문법 예시**다. 검증에서 정한 수치로 바꾼다.

```json
[
  {"max_seconds": 0.1, "method": "A"},
  {"segments": ["LFoot", "RFoot"], "components": ["position", "rotation"], "min_seconds": 0.1, "max_seconds": 2.0, "method": "D"}
]
```

각 규칙은 `min_seconds < 결측 길이 ≤ max_seconds`에서 적용하며, 위에서부터 첫 일치를 사용한다. 부위나 성분 목록을 생략하면 전체에 해당한다. 규칙에 없는 결측은 `outside_policy`로 보류한다. 전역 `--max-gap`도 함께 적용한다.

## 출력 경로와 데이터 읽기

원본이 `raw/S03/kick_01/`이면 각 단계의 결과는 아래와 같다. 단일 bag을 변환 입력으로 줄 때는 그 bag 이름을 상대 경로로 사용한다.

```text
continuous/S03/kick_01/{trial.npz, inventory.json}
repaired_npz/S03/kick_01/{repaired.npz, gaps.json}
repaired_bags/S03/kick_01/{metadata.yaml, 저장 파일, repair_sources.npz}
```

NPZ는 `allow_pickle=False`로 읽는다. `time_ns`는 bag 기록 시각 기준 공통 격자, `acc_sensor`·`gyro`는 [시간,9,3], `mocap_pos`·`mocap_quat`는 [시간,15,3/4]이다. 센서·부위 순서는 파일의 `imu_names`·`segment_names`에서 확인한다. 세그먼트 번호 j의 `raw_time_{j}`, `raw_header_{j}`, `raw_pos_{j}`, `raw_quat_{j}`는 원래 수신한 시각과 성분을 보관한다. `raw_pos_qc_{j}`·`raw_rot_qc_{j}`의 비트 1·2는 각각 장시간 값 반복·급변 의심 표시다. 이 표시는 실측값을 자동 삭제하지 않는다.

`repaired.npz`는 원래 배열과 `filled_pos`, `filled_quat`를 함께 담는다. `filled_pos_source`·`filled_rot_source` 값은 **0 미복원, 1 원관측, 2 정상 시간 정렬, 3 복원**이다. `pos_gap_id`·`rot_gap_id`로 `gaps.json`의 구간별 방법·경계 잔차·보류 사유를 찾을 수 있다. 보간법이 채운 프레임 수를 확인하는 예시는 다음과 같다.

```python
import numpy as np

with np.load("repaired_npz/S03/kick_01/repaired.npz", allow_pickle=False) as trial:
    foot = trial["segment_names"].tolist().index("LFoot")
    filled = trial["filled_pos_source"][:, foot] == 3
    seconds = (trial["time_ns"] - trial["time_ns"][0]) * 1e-9
    print("복원한 왼발 위치 프레임 수", int(filled.sum()))
    print("촬영 시작 기준 시각(초)", seconds[filled])
```

새 bag은 원본과 같은 SQLite3/MCAP 저장 형식을 쓰고 원본 토픽의 기록 시각과 직렬화 메시지를 복사한다. `/repaired/...`에는 정상 관측과 복원 PoseStamped를 함께 기록한다. 위치와 방향이 모두 갖춰져야 하며 새로 만든 메시지는 원 토픽 단위·frame_id·헤더 시계에 맞춰 쓴다. 헤더 시각을 신뢰하기 어려워 쓰지 못한 경우는 `repair_sources.npz`의 `skipped_json`에 남는다. 원본과 새 bag의 분할 파일 개수는 다를 수 있다.

### 별도 내보내기와 육안 점검

아래 명령은 이미 생성한 복원 NPZ를 사용한다. bag을 따로 내보낼 때는 원본 토픽 복사를 위해 원본 bag이 필요하다. 원본을 옮겼으면 `--original-bag`으로 실제 경로를 준다. 원본 ID를 대조한 뒤 결과를 공개한다.

```bash
FIXED="$DATA/repaired_npz/S03/kick_01/repaired.npz"
python -m dataset_interpolate export-bag "$FIXED" \
  --original-bag "$DATA/raw/S03/kick_01" --output "$DATA/exported_bags"
python -m dataset_interpolate preview "$FIXED" \
  --start 0 --duration 4 --stride 2 --output "$DATA/kick_review.gif"
python -m dataset_interpolate export-windows "$FIXED" \
  --include-filled --output "$DATA/four_imu/S03/kick_01"
```

`preview`의 시각 단위는 촬영 시작 기준 초다. GIF에서 실측·정렬·복원·미복원을 색으로 확인한다. `export-windows`는 기존 4-IMU 자세 학습용 1초 NPZ를 내보낸다. 기본은 원래 모캡만 사용하고, `--include-filled`를 준 경우 복원 라벨을 허용한다. 복원 모델 자체를 학습할 때는 위의 연속 NPZ를 사용한다.

출력 파일이나 결과 폴더가 이미 있으면 새 경로를 지정한다. 배치 중단 시 완료된 trial은 보존된다. NPZ 생성 후 bag 쓰기만 실패했다면 `export-bag`으로 재시도할 수 있다. 실제 학습·복원 전에 합성 SQLite3/MCAP 왕복과 결측 처리 테스트를 실행하려면 패키지 디렉터리에서 `python -m pytest -q`를 사용한다.
