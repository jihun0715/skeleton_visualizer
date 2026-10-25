# posture_estimator

양측 허벅지·정강이의 IMU 4개로 **Pelvis 기준 mocap segment 원점 XYZ**를 예측합니다.
`dataset_forming`이 만든 NPZ를 그대로 읽으며 ROS, SMPL, 외부 모델 가중치가 필요하지 않습니다.
현재 데이터에 score/action label이 없으므로 posture 회귀만 학습합니다.

## Docker에서 시작

Linux x86_64 NVIDIA GPU 환경을 대상으로 합니다. CUDA 12.8.1 + Ubuntu 22.04 +
Miniconda/Python 3.11 + PyTorch 2.9.1 cu128을 사용합니다. RTX 4060을 포함한 Ada와
Ampere를 대상으로 구성했습니다. 호스트에 Docker, 해당 CUDA 런타임을 지원하는 NVIDIA
드라이버 및 NVIDIA Container Toolkit이 있어야 합니다. 컨테이너가 호스트 드라이버를
설치하거나 변경하지는 않습니다.

```bash
cd /path/to/soccer_ws
./scripts/docker_build.sh
./scripts/docker.sh --dataset /absolute/path/to/dataset
```

예시 Dockerfile의 CUDA → apt → Miniconda → Python 환경 → PyTorch → 의존성 설치
순서를 유지했습니다. 차선 검출 프로젝트 클론, DALI, OpenCV 소스 빌드는 제거했습니다.

| 호스트 | 컨테이너 |
|---|---|
| `soccer_ws/src/posture_estimator` | `/posture_estimator` — 기본 작업 디렉터리, 읽기/쓰기 |
| `--dataset`으로 지정한 디렉터리 | `/dataset` — 읽기 전용 |
| `src/posture_estimator/runs` | `/posture_estimator/runs` — 학습·테스트 결과 영구 저장 |

`--dataset`을 생략하면 `soccer_ws/dataset`을 사용합니다. 기본 GPU는 호스트의 0번이며
`--gpu 1`, `--gpu all`, `--cpu`로 변경할 수 있습니다. GPU 한 개만 전달하면 컨테이너
안에서는 보통 `cuda:0`으로 보입니다. 호스트 UID/GID로 실행하므로 결과 파일이 root 소유가
되지 않습니다. 종료 시 컨테이너는 제거되지만 소스와 `runs/`는 남습니다.

```bash
# GPU와 CUDA wheel 확인
./scripts/docker.sh --dataset /absolute/path/to/dataset -- \
  python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

# Linux 데스크톱에서 interactive skeleton viewer 사용
./scripts/docker.sh --dataset /absolute/path/to/dataset --gui
```

`--gui`는 X11 socket, `DISPLAY`, 존재하는 Xauthority cookie를 전달합니다. 호스트 GUI
세션에서 실행하세요. SSH/headless 서버에서는 아래 GIF/MP4/PNG 파일 출력을 사용할 수 있습니다.
`--name`으로 컨테이너 이름, `--image`로 이미지 태그를 바꿀 수 있습니다.
스크립트는 이미 존재하는 같은 이름의 컨테이너를 자동 삭제하지 않습니다.

## 학습

학습 설정은 [`config/train.json`](config/train.json), 테스트 설정은
[`config/test.json`](config/test.json)에 따로 있습니다. 컨테이너 내부 `/posture_estimator`에서
설정 파일을 수정한 뒤 실행하면 됩니다. 개별 학습·테스트 옵션은 명령행 인자로 받지 않습니다.

`config/train.json`에서 아래 항목을 실제 데이터 경로로 바꾸세요. **서로 분리된 bag/trial 경로**를
여러 개 지정할 수 있으며, 디렉터리 아래의 모든 `.npz`를 재귀적으로 검색합니다.
아래는 수정할 주요 항목이며, 나머지 모델·학습 설정도 같은 파일에 있습니다.

```json
{
  "train_dir": [
    "/dataset/Soccer_Mocap/train_trial_1",
    "/dataset/Soccer_Mocap/train_trial_2"
  ],
  "val_dir": [],
  "output": "../runs/baseline",
  "epochs": 100,
  "batch_size": 64,
  "num_workers": 4,
  "device": "auto",
  "resume": null
}
```

실행:

```bash
python -m posture_estimator.train
```

기본 설정 파일은 현재 작업 디렉터리의 `config/train.json`입니다. 다른 설정 파일은
`python -m posture_estimator.train --config config/my_train.json`으로 선택합니다.
**JSON 안의 상대 경로는 해당 설정 파일이 있는 디렉터리를 기준으로 해석**합니다.
따라서 기본 파일에서 `../runs/baseline`은 `/posture_estimator/runs/baseline`입니다.
절대 경로와 `~`도 사용할 수 있습니다. JSON에는 주석을 넣을 수 없습니다.

`val_dir`는 선택 사항입니다. 예를 들어 `["/dataset/Soccer_Mocap/validation_trial"]`로
지정하면 validation MPJPE가 가장 낮은 모델을 `best.pt`로 저장합니다. 빈 배열 `[]`이면
training loss가 가장 낮은 모델을 저장하며, 이때는 검증 성능에 따른 선택이 아닙니다.
임의의 NPZ 단위 random split은 수행하지 않습니다.

기본 인접 윈도우는 98% 겹칩니다. 사용자 지정 경로끼리 시간 윈도우가 겹치지 않도록
분리해야 합니다. 완전히 같은 NPZ 파일이 train/validation에 동시에 지정되면 거부하지만,
다른 파일명으로 저장된 동일 원본·겹치는 시간까지 자동 탐지하는 것은 아닙니다.
폴더명 `70`, `100`을 피험자 ID나 score로 해석하지 않습니다.

학습·검증 batch 진행률은 tqdm에 표시하며 현재 loss와 segment 위치 오차(mm)를 보여줍니다.

| 설정 키 | 기본값 |
|---|---|
| `embedding_size` | 512 |
| `hidden_size` | 512, LSTM 방향별 크기 |
| `num_layers` | 2 |
| `dropout` | 0.2 |
| `learning_rate` | 0.0003 |
| `weight_decay` | 0 |
| `grad_clip` | 1.0; 0이면 비활성화 |
| `velocity_weight` | 0; 필요하면 작은 값으로 추가 실험 |
| `seed` | 42 |

Optimizer는 AdamW입니다. `"device": "auto"`는 CUDA가 있으면 CUDA, 아니면 CPU를 사용합니다.
GPU 메모리가 부족하면 `batch_size`를 줄이세요. 데이터 로더 문제를 조사할 때는
`"num_workers": 0`으로 설정하면 원본 파일 경로가 포함된 오류를 바로 볼 수 있습니다.

출력:

```text
runs/baseline/
├── best.pt          # validation MPJPE 또는 training loss 기준 최적 모델
├── last.pt          # 마지막 완료 epoch; optimizer와 RNG 포함
├── config.json      # 실행 기록: 모델, 학습, 센서·segment 순서, 좌표계/정규화 설정
├── history.json     # epoch별 train/validation loss 및 지표
├── train_files.txt  # 사용한 정확한 파일 목록
└── val_files.txt
```

출력 폴더의 `config.json`은 실행 메타데이터를 기록한 파일이며, 입력용 `config/train.json`과
다릅니다. 기존 결과를 실수로 덮어쓰지 않도록 새 학습에는 빈 `output` 경로가 필요합니다.
학습을 재개하려면 `config/train.json`의 다음 항목을 바꾼 뒤 같은 명령을 실행하세요.
`epochs`는 추가 횟수가 아니라 최종 누적 epoch 수입니다.

```json
{
  "resume": "../runs/baseline/last.pt",
  "output": "../runs/baseline",
  "epochs": 200
}
```

모델 구조, optimizer, loss, seed 설정은 체크포인트에서 복원합니다. 재개할 때도 같은 데이터
경로를 지정하세요. 새로운 빈 output 폴더로 재개하면 history는
이어받지만 `best.pt`는 새로 실행한 epoch 중에서 선택합니다. 같은 폴더에서는 기존 best를 유지합니다.
새 학습을 시작할 때는 `resume`을 다시 `null`로 바꾸세요.

## 테스트와 GT/예측 비교

[`config/test.json`](config/test.json)의 체크포인트와 테스트 경로를 수정합니다.
지정한 테스트 경로 아래 모든 NPZ를 평가하며, 학습 경로와의 분리는 사용자가 지정합니다.

```json
{
  "checkpoint": "../runs/baseline/best.pt",
  "test_dir": ["/dataset/Soccer_Mocap/test_trial"],
  "output": "../runs/test_trial",
  "batch_size": 64,
  "num_workers": 4,
  "device": "auto",
  "save_predictions": false,
  "visualize": false,
  "visualization_output": null,
  "visualize_max_frames": 500,
  "up_axis": "z"
}
```

컨테이너 내부 `/posture_estimator`에서 실행합니다.

```bash
python -m posture_estimator.test
```

기본 설정 파일은 `config/test.json`입니다. 다른 설정 파일은
`python -m posture_estimator.test --config config/my_test.json`으로 선택합니다.
학습과 마찬가지로 JSON 안의 상대 경로는 설정 파일이 있는 디렉터리를 기준으로 해석하며,
`output`에는 빈 디렉터리를 지정해야 합니다.

`"visualize": true`로 설정하면 **GT 파랑 / IMU 예측 주황**을 같은 3D 좌표축 위에 표시합니다.
재생/일시정지 버튼과 프레임 slider가 있으며 마우스로 시점을 회전할 수 있습니다.
실제 mocap의 수직축이 Y라면 `"up_axis": "y"`를 사용하세요. 기본값은 Z입니다.
이 옵션은 카메라 방향만 바꾸며 데이터 calibration이나 좌표계 회전을 수행하지 않습니다.

시각화는 정렬된 첫 번째 테스트 bag의 최대 500개 고유 timestamp를 사용합니다.
겹치는 윈도우의 같은 timestamp 예측은 평균해 반복 재생을 피합니다.
`"visualize_max_frames": 1500`으로 길이를 늘릴 수 있습니다. 여러 bag 중 특정 동작을 보고 싶으면
그 bag 경로를 `test_dir`로 지정하세요. **평가 지표는 시각화 길이와 관계없이 모든 테스트
윈도우를 사용**하며, 같은 timestamp도 각 윈도우에 나타난 횟수만큼 집계합니다.

GUI가 없는 서버에서는 `config/test.json`의 다음 항목을 바꾼 뒤 같은 테스트 명령을 실행해
파일로 저장합니다.

```json
{
  "output": "../runs/test_export",
  "visualize": false,
  "visualization_output": "../runs/test_export/overlay.gif",
  "visualize_max_frames": 250
}
```

`.png`는 첫 프레임, `.gif`는 Pillow 애니메이션, `.mp4`는 ffmpeg 동영상을 저장합니다.
Docker에는 필요한 의존성이 포함되어 있습니다. 동영상 출력은 timestamp 간격의 중앙값으로
재생하므로 누락 구간이 있으면 실제 경과 시간과 재생 시간은 달라질 수 있습니다.

테스트 출력:

- `metrics.json`: 전체·하체 평균 segment 위치 오차 `mpjpe_mm`, `lower_body_mpjpe_mm`,
  좌표별 RMSE, segment별 오차, 평가 개수, 스키마. Pelvis는 전체·하체 평균에서 제외합니다.
- `test_files.txt`: 사용한 테스트 파일 목록.
- `predictions/*.npz`: `"save_predictions": true` 설정 시 `pred_pose`, `target_pose`, `time_ns`,
  `segment_names`, `source_file`. Pose shape은 `[T,J,3]`, 단위는 m입니다.
- `preview.npz`: 시각화 요청 시 timestamp 중복을 합친 pose와 상대 시간.

여기서 MPJPE라는 키는 편의를 위한 이름이며 측정 대상은 **해부학적 관절 중심이 아닌
mocap segment 원점**입니다. 스켈레톤 연결선 역시 이 원점 사이를 잇는 표시용 graph입니다.

## 모델과 loss

```text
x [B,T,48]
  → Linear(48,512) + ReLU + Dropout
  → 2-layer BiLSTM (hidden=512 each direction)
  → shared features [B,T,1024]
  → pose Linear head
  → pelvis-relative XYZ [B,T,J,3]
```

`model.py`의 `backbone`, `pose_head`, `forward_features()`를 분리했습니다. 나중에 score 정답이
추가되면 shared features에 별도 head를 연결할 수 있습니다. 현재 score나 action scaling은 없습니다.
Pelvis를 제외한 J−1개의 XYZ를 예측하고 Pelvis 위치에는 정확한 0을 삽입합니다.

기본 loss는 Pelvis를 제외한 좌표의 MSE입니다.

```text
L_position = mean((pred_xyz - gt_xyz)^2)                       # m²
L_velocity = mean(((pred[t]-pred[t-1]) / dt
                 - (gt[t]-gt[t-1]) / dt)^2)                    # (m/s)²
L = L_position + velocity_weight * L_velocity
dt = 1 / sample_rate_hz
```

`velocity_weight=0`이 기본입니다. 양수로 설정하면 GT의 움직임 속도까지 맞춥니다.
현재 target이 segment 원점이므로 해부학적 bone-length 제약이나 관절 회전/FK loss는 넣지 않았습니다.
BiLSTM은 윈도우 전체를 사용하므로 각 프레임에 미래 문맥이 들어갑니다. 무지연 causal 추론 모델은 아닙니다.

## NPZ 계약

`allow_pickle=False`로 로드합니다. 입력은 이미 정규화된 `x`를 그대로 사용하며,
가속도를 다시 30으로 나누거나 feature를 재배열하지 않습니다.

```text
x = [4 IMU 가속도 12값 / 30, 4 IMU 회전행렬 36값]  → [T,48]
IMU 순서 = LThigh, RThigh, LShank, RShank
y = Pelvis 위치를 뺀 segment XYZ                   → [T,3J]
```

기본 T=50, J=15지만 실제 shape, sampling rate, segment 순서와 전처리 설정은 파일에서 읽습니다.
한 학습/테스트 실행 안의 window 길이, 센서·segment 순서, rate, 정규화/좌표계 설정은 같아야 합니다.
첫 파일과 이후 읽는 각 파일에서 shape, finite 값, Pelvis=0, uniform time, metadata 등을 검사합니다.
학습 스키마를 checkpoint에 저장하고 테스트 데이터와 비교해 잘못된 순서/설정을 거부합니다.

필수 필드는 `x`, `y`, `time_ns`, `imu_names`, `segment_names`, `sample_rate_hz`,
`metadata_json`이며 현재 `dataset_forming`의 schema_version 1을 지원합니다.
`imu_valid`, `mocap_valid`가 있으면 모두 true여야 합니다. 선택 항목 gyro와 mocap quaternion의
NaN이나 false mask는 이 모델의 입력/target에 쓰이지 않습니다.

데이터에 기록된 IMU reference↔mocap calibration, 중력 및 시간 지연 보정 상태를 그대로
따릅니다. 이 패키지가 미보정 데이터를 자동으로 보정하지 않습니다.

## 설치와 검증

Docker 없이 Python 3.11 이상 환경에서도 실행할 수 있습니다. GPU를 사용한다면 먼저
환경에 맞는 PyTorch wheel을 설치하고 다음을 실행하세요.

```bash
cd soccer_ws/src/posture_estimator
python -m pip install -e '.[test]'
python -m pytest -q
```

`COLCON_IGNORE`가 있어 기존 ROS 패키지 빌드에 PyTorch 설치를 요구하지 않습니다.
데이터 로더, loss의 단위/gradient, 체크포인트 학습·재개·테스트, headless overlay를 합성 데이터로
검증합니다. 실제 수집 데이터의 정확도나 GPU 학습 속도는 실제 데이터/학습 PC에서 평가해야 합니다.

## 설계 출처

[IMUPoser, CHI 2023, §4.1](https://arxiv.org/html/2304.12518v1)의 FC embedding과
BiLSTM 기반 시계열 회귀 아이디어를 참고했습니다. 해당 논문의 코드·가중치·유틸리티를
편입하지 않고 PyTorch 기본 모듈로 새로 작성했습니다. 입력은 자체 NPZ, 출력은 segment XYZ이며,
원 논문의 SMPL 회전 출력·FK·회전 보정·사전학습 파이프라인을 재현한 모델은 아닙니다.
논문의 성능 수치를 이 구현의 성능으로 간주하지 않습니다.
