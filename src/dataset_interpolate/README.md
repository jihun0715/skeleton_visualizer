# dataset_interpolate

9개 IMU와 모캡을 기록한 ROS 2 bag에서 부위별 자세 공백을 복원하는 오프라인 패키지다. 촬영 한 회를 **연속 NPZ 하나**로 저장하고, 그중 깨끗한 1초 윈도우로 학습한다. 복원 시에는 IMU를 1초씩 겹쳐 읽어 전체 시각의 예측을 합친다. 결측이 여러 윈도우에 걸쳐도 해당 부위가 실제로 사라지고 다시 관측된 양끝에서 한 번 보정한다.

## Docker로 시작하기

호스트의 `soccer_ws` 디렉터리에서 실행한다. Docker 이미지에는 패키지 소스, PyTorch, rosbag 입출력 도구와 테스트가 들어 있다. 코드를 수정한 후에는 이미지를 다시 빌드한다.

먼저 원본 bag과 결과를 보관할 **서로 다른 호스트 디렉터리**를 지정한다. 아래 경로는 사용 예시이므로 실제 경로로 바꾼다.

```bash
RAW_DIR=/data/soccer/raw
RESULT_DIR=/data/soccer/results
mkdir -p "$RESULT_DIR"
```

**NVIDIA GPU를 사용하는 Linux AMD64 호스트**에서는 기본 이미지 `dataset-interpolate:latest`를 빌드한다. CUDA 12.8과 PyTorch 2.9.1을 사용하며, 호스트 Docker에서 NVIDIA GPU에 접근할 수 있어야 한다. 아래 명령은 0번 GPU를 컨테이너에 연결한다.

```bash
./scripts/dataset_interpolate/docker_build.sh
./scripts/dataset_interpolate/docker.sh --dataset "$RAW_DIR" --output "$RESULT_DIR" --gpu 0
```

**CPU로 실행할 때**는 호스트의 기본 플랫폼용 이미지 `dataset-interpolate:cpu`를 빌드하고 런처에도 `--cpu`를 지정한다.

```bash
./scripts/dataset_interpolate/docker_build.sh --cpu
./scripts/dataset_interpolate/docker.sh --dataset "$RAW_DIR" --output "$RESULT_DIR" --cpu
```

런처는 `/opt/dataset_interpolate`에서 Bash를 연다. 컨테이너의 `/dataset`은 원본 디렉터리의 읽기 전용 마운트이고, `/output`은 결과를 쓸 수 있는 마운트다. 프로세스는 호스트 사용자의 UID·GID로 실행되며, 컨테이너 종료 후에도 `/output`에 쓴 파일은 호스트의 `$RESULT_DIR`에 남는다.

## 전체 실행 예시

이제 **컨테이너 Bash 안에서** 다음 명령을 실행한다. `S01`, `S02`, `S03`, `kick_01`은 사용 예시다. 여기서는 서로 다른 피험자의 촬영을 학습·검증·시험으로 나눈다. GPU 예시의 `--device cuda`는 CPU 컨테이너에서 `--device cpu`로 바꾼다.

```bash
# 1. 각 metadata.yaml을 촬영 한 회로 읽고 원본의 상대 경로를 유지한다.
python -m dataset_interpolate convert /dataset /output/continuous --position-unit mm

# 2. 학습·검증용 촬영을 명시한다. best.pt와 training.json을 함께 저장한다.
python -m dataset_interpolate train \
  --train /output/continuous/S01 --val /output/continuous/S02 \
  --output /output/runs/pose_trunk --device cuda

# 3. 검증용 정상 모캡을 가려 보간법을 비교한다.
python -m dataset_interpolate evaluate /output/continuous/S02 \
  --checkpoint /output/runs/pose_trunk/best.pt --split validation \
  --durations 0.1 0.5 1 2 3 --patterns foot leg mixed pelvis all \
  --output /output/validation --device cuda

# 4. 선택한 방법으로 복원 NPZ와 새 bag을 한 번에 만든다.
python -m dataset_interpolate restore /output/continuous/S03 \
  --checkpoint /output/runs/pose_trunk/best.pt --method D --max-gap 3 \
  --output /output/repaired_npz --bag-output /output/repaired_bags --device cuda
```

`--bag-output`을 생략하면 원본 bag 없이 연속 NPZ와 체크포인트만으로 복원한다. 검증에서 결정한 조건을 고정한 후, 시험용 촬영은 `evaluate ... --split test`로 별도로 평가한다. 검증 모드는 학습 bag과의 중복을, 시험 모드는 학습·검증 양쪽과의 중복을 거부한다. 피험자 ID가 양쪽에 기록돼 있으면 ID 중복도 검사한다.

### 변환 전 확인할 항목

- 입력은 `metadata.yaml`을 포함한 SQLite3(.db3) 또는 MCAP ROS 2 bag 디렉터리, 또는 그 상위 디렉터리다. 기본 토픽은 `/ebimu/imu_0/data`부터 `/ebimu/imu_8/data`까지다. 1·2·3·4번의 기본 이름은 `LThigh`, `RThigh`, `LShank`, `RShank`이다. 나머지는 `imu_0`, `imu_5` 등 번호로 표시한다.
- 실제 착용표를 반영하려면 호스트의 `$RESULT_DIR/sensors.json`에 저장한 뒤 `--sensors /output/sensors.json`으로 **9개씩 같은 순서**의 `imu_topics`와 `imu_names` 문자열 목록을 전달한다. 같은 체크포인트를 적용할 trial들은 이 순서와 샘플링 주파수가 같아야 한다.
- 기본값은 50 Hz, 입력 모캡 위치 mm, 내부 단위 m, quaternion 순서 xyzw다. `--rate`와 `--position-unit {mm,cm,m}`으로 지정할 수 있다. 전역 Z축이 위쪽이고 바닥 z=0이며, 모캡 회전은 세그먼트→전역 방향이라는 전제를 수집 설정과 대조한다.
- 활성 Body 그룹이 여러 개이면 변환 명령이 후보를 표시한다. 착용자의 그룹을 `--group /Body0_dynamic`처럼 지정한다. 각 그룹 안에서만 15개 세그먼트를 찾는다.
- 여러 bag 중 하나만 고르거나 중단된 일괄 변환의 나머지를 처리할 때는 **같은 원본 루트**에 `--only S01/kick_01`을 사용한다. 여러 번 지정할 수 있다. 확인한 피험자 ID는 `--subject-id S01`로 해당 호출의 모든 bag에 기록한다.
- 원본과 동일 녹화의 `_humble` 사본을 함께 보관했다면 학습·평가에는 한쪽만 선택한다. 복사본은 원본 메시지와 시각으로 계산한 bag ID로 식별한다.
- 변환 결과의 `inventory.json`에는 토픽별 메시지 수, 주기, 간격 공백, 무효값, 헤더 시각 이상 등이 들어 있다. 측정된 토픽과 단위를 여기서 먼저 확인한다. IMU covariance의 -1 표시는 기록하고, 채널 유효성은 실제 수치로 판정한다.

### 학습 데이터와 체크포인트

모델은 매 프레임 9개 IMU를 입력받고 두 헤드가 양방향 LSTM의 출력을 공유한다. `pose_head`는 골반 상대 위치와 yaw를 정규화한 각 부위 회전을, `trunk_head`는 몸통 원점의 전역 높이(m)와 몸통 좌표계 속도(m/s) 3축을 예측한다. 학습에는 이 두 헤드만 사용한다.

위 학습 예시는 아래 기본값으로 100 epoch를 실행한다. 값을 조정하려면 `train` 명령에 해당 옵션을 추가한다. 적용한 값은 실행 디렉터리의 `training.json`에서 `settings`로 확인할 수 있다.

| 설정 | `train` 옵션 | 기본값 |
|---|---|---|
| AdamW 학습률 / weight decay | `--learning-rate` / `--weight-decay` | 0.0003 / 0 |
| 임베딩 크기 / 방향별 은닉 크기 | `--embedding-size` / `--hidden-size` | 512 / 512 |
| BiLSTM 층 수 / dropout | `--num-layers` / `--dropout` | 2 / 0.2 |
| 자세 속도 손실 가중치 | `--velocity-weight` | 0 |
| 자세 회전 손실 가중치 | `--orientation-weight` | 0.01 |
| 몸통 높이·속도 손실 가중치 | `--trunk-weight` | 0.01 |
| 배치 크기 / epoch 수 | `--batch-size` / `--epochs` | 64 / 100 |

`--velocity-weight`는 골반을 제외한 각 부위의 정규화된 위치에서 인접 프레임 간 차분에 샘플링 주파수를 곱해 구한 속도(m/s)의 예측 오차에 적용한다. 기본값 0에서는 이 손실을 끈다. 몸통 좌표계 속도는 별도로 `--trunk-weight`를 적용해 학습한다.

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

부위별 선택은 호스트의 `$RESULT_DIR/policy.json`에 저장한 뒤 `restore`에 `--policy /output/policy.json`을 추가해 적용한다. 아래는 **문법 예시**다. 검증에서 정한 수치로 바꾼다.

```json
[
  {"max_seconds": 0.1, "method": "A"},
  {"segments": ["LFoot", "RFoot"], "components": ["position", "rotation"], "min_seconds": 0.1, "max_seconds": 2.0, "method": "D"}
]
```

각 규칙은 `min_seconds < 결측 길이 ≤ max_seconds`에서 적용하며, 위에서부터 첫 일치를 사용한다. 부위나 성분 목록을 생략하면 전체에 해당한다. 규칙에 없는 결측은 `outside_policy`로 보류한다. 전역 `--max-gap`도 함께 적용한다.

## 출력 경로와 데이터 읽기

원본이 `/dataset/S03/kick_01/`이면 각 단계가 같은 상대 경로를 보존한다. 아래 결과는 모두 호스트의 `$RESULT_DIR`에서도 확인할 수 있다. 단일 bag을 변환 입력으로 줄 때는 그 bag 이름을 상대 경로로 사용한다.

```text
/output/continuous/S03/kick_01/{trial.npz, inventory.json}
/output/repaired_npz/S03/kick_01/{repaired.npz, gaps.json}
/output/repaired_bags/S03/kick_01/{metadata.yaml, 저장 파일, repair_sources.npz}
```

NPZ는 `allow_pickle=False`로 읽는다. `time_ns`는 bag 기록 시각 기준 공통 격자, `acc_sensor`·`gyro`는 [시간,9,3], `mocap_pos`·`mocap_quat`는 [시간,15,3/4]이다. 센서·부위 순서는 파일의 `imu_names`·`segment_names`에서 확인한다. 세그먼트 번호 j의 `raw_time_{j}`, `raw_header_{j}`, `raw_pos_{j}`, `raw_quat_{j}`는 원래 수신한 시각과 성분을 보관한다. `raw_pos_qc_{j}`·`raw_rot_qc_{j}`의 비트 1·2는 각각 장시간 값 반복·급변 의심 표시다. 이 표시는 실측값을 자동 삭제하지 않는다.

`repaired.npz`는 원래 배열과 `filled_pos`, `filled_quat`를 함께 담는다. `filled_pos_source`·`filled_rot_source` 값은 **0 미복원, 1 원관측, 2 정상 시간 정렬, 3 복원**이다. `pos_gap_id`·`rot_gap_id`로 `gaps.json`의 구간별 방법·경계 잔차·보류 사유를 찾을 수 있다. 보간법이 채운 프레임 수를 확인하는 예시는 다음과 같다.

```python
import numpy as np

with np.load("/output/repaired_npz/S03/kick_01/repaired.npz", allow_pickle=False) as trial:
    foot = trial["segment_names"].tolist().index("LFoot")
    filled = trial["filled_pos_source"][:, foot] == 3
    seconds = (trial["time_ns"] - trial["time_ns"][0]) * 1e-9
    print("복원한 왼발 위치 프레임 수", int(filled.sum()))
    print("촬영 시작 기준 시각(초)", seconds[filled])
```

새 bag은 원본과 같은 SQLite3/MCAP 저장 형식을 쓰고 원본 토픽의 기록 시각과 직렬화 메시지를 복사한다. `/repaired/...`에는 정상 관측과 복원 PoseStamped를 함께 기록한다. 위치와 방향이 모두 갖춰져야 하며 새로 만든 메시지는 원 토픽 단위·frame_id·헤더 시계에 맞춰 쓴다. 헤더 시각을 신뢰하기 어려워 쓰지 못한 경우는 `repair_sources.npz`의 `skipped_json`에 남는다. 원본과 새 bag의 분할 파일 개수는 다를 수 있다.

### 별도 내보내기와 육안 점검

아래 명령은 이미 생성한 복원 NPZ를 사용한다. bag을 따로 내보낼 때는 원본 토픽 복사를 위해 원본 bag이 필요하다. 연속 NPZ의 원본 경로는 `/dataset/...`로 기록하므로 다음 실행에서도 같은 bag 루트를 `/dataset`에 마운트한다. 상대 경로까지 바뀌었다면 `--original-bag`에 컨테이너에서 보이는 새 경로를 준다. 원본 ID를 대조한 뒤 결과를 공개한다.

```bash
FIXED=/output/repaired_npz/S03/kick_01/repaired.npz
python -m dataset_interpolate export-bag "$FIXED" \
  --original-bag /dataset/S03/kick_01 --output /output/exported_bags
python -m dataset_interpolate preview "$FIXED" \
  --start 0 --duration 4 --stride 2 --output /output/kick_review.gif
python -m dataset_interpolate export-windows "$FIXED" \
  --include-filled --output /output/four_imu/S03/kick_01
```

`preview`의 시각 단위는 촬영 시작 기준 초다. GIF에서 실측·정렬·복원·미복원을 색으로 확인한다. `export-windows`는 기존 4-IMU 자세 학습용 1초 NPZ를 내보낸다. 기본은 원래 모캡만 사용하고, `--include-filled`를 준 경우 복원 라벨을 허용한다. 복원 모델 자체를 학습할 때는 위의 연속 NPZ를 사용한다.

출력 파일이나 결과 폴더가 이미 있으면 새 경로를 지정한다. 배치 중단 시 완료된 trial은 보존된다. NPZ 생성 후 bag 쓰기만 실패했다면 `export-bag`으로 재시도할 수 있다.

## 컨테이너 테스트

컨테이너 Bash에서 `pytest -q`를 실행하면 이미지에 포함된 합성 SQLite3/MCAP 왕복과 결측 처리 테스트를 수행한다. 대화형 컨테이너에서 `exit`로 나온 뒤, **호스트의 `soccer_ws`**에서 명령 하나만 실행하려면 런처의 `--` 뒤에 명령을 붙인다. 아래는 위에서 빌드한 GPU 이미지 예시이며, CPU 이미지는 `--gpu 0`을 `--cpu`로 바꾼다.

```bash
./scripts/dataset_interpolate/docker.sh --dataset "$RAW_DIR" --output "$RESULT_DIR" --gpu 0 -- pytest -q
```
