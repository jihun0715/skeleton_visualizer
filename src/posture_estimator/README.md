# posture_estimator

양측 허벅지·정강이의 IMU 4개로 **Pelvis 기준, yaw가 정규화된 mocap segment 원점 XYZ와 방향**을 예측합니다.
NPZ에는 센서마다 로컬 가속도 3 + 로컬 각속도 3 + roll/pitch/yaw 3을 저장합니다.
총 36열에서 설정에 따라 yaw 4열 또는 orientation 12열만 제외해 32/24차원으로 입력합니다.
Euler 변환과 trunk GT 계산은 `dataset_forming`에서 끝내며, 로더는 정해진 열만 선택합니다.
ROS, SMPL, 외부 모델 가중치가 필요하지 않습니다.
공유 backbone에 `pose_head`, `balance_head`, `energy_head`, `trunk_head`를 연결합니다.
Pose와 trunk 높이·몸통 좌표계 3D 속도는 프레임별, balance와 energy는 윈도우별로 예측합니다. 보조 라벨은 데이터 경로에서 읽습니다.

## IMU 입력 모드와 새 데이터 형식

`train.json`의 `imu_orientation`을 선택합니다. 두 모드 모두 가속도와 각속도를 사용합니다.

| 설정 | 입력 | 차원 |
|---|---|---|
| `"none"` (기본) | 센서별 `[ax, ay, az, gx, gy, gz]` | 24 |
| `"no_yaw"` | 센서별 `[ax, ay, az, gx, gy, gz, roll, pitch]` | 32 |

NPZ `x`는 항상 센서별 `[ax, ay, az, gx, gy, gz, roll, pitch, yaw]` 9열씩, 총 36열입니다.
가속도만 `feature_acc_divisor`로 나누며, 각속도는 rad/s, Euler는 rad입니다.
`no_yaw`에서는 0부터 센 `[8,17,26,35]` 열만 제외합니다. Quaternion의 z 성분을 지우는 것이 아닙니다.
테스트와 resume는 체크포인트의 모드를 복원합니다. `test.json`에 별도 입력 모드를 지정하지 않습니다.
입력 IMU orientation을 꺼도 **출력 mocap orientation head와 GT는 유지**합니다.

가속도는 ROS 메시지에 기록된 **센서 로컬 값**을 사용합니다. IMU orientation으로 가속도를
회전시키거나, mocap orientation으로 입력을 보정하지 않습니다. `none`에서는 IMU quaternion의
유효 여부에 따라 학습 윈도우를 버리지 않습니다. `no_yaw`는 사용되는 roll/pitch가 유효해야 합니다.

Euler 규칙은 `R_sensor_to_reference = Rz(yaw) @ Ry(pitch) @ Rx(roll)`입니다.
이때 reference Z가 수직축이면 roll/pitch는 공통 heading 회전에 불변입니다.
실제 ROS 발행 코드의 축·회전 방향·센서 motion offset이 이 조건에 맞는지는 별도 확인 대상입니다.
이는 자북 heading 입력을 제외하는 방법이며, 센서 펌웨어의 자기장 오차까지 제거한다는 보장은 아닙니다.
Pitch ±90°의 Euler 특이점에서는 roll=0으로 정하고 결합된 회전은 yaw에 담습니다.

**NPZ schema 3 / checkpoint format 4부터 적용합니다.** 이전 48/60열 NPZ를 로더에서 매번
변환하지 않습니다. 원본 bag에서 `dataset_forming --overwrite`로 재생성하고, `resume: null`과
새 output으로 학습하세요. 원본 bag과 이전 가중치는 자동으로 삭제하지 않습니다.

## Docker에서 시작

Linux x86_64 NVIDIA GPU 환경을 대상으로 합니다. CUDA 12.8.1 + Ubuntu 22.04 +
Miniconda/Python 3.11 + PyTorch 2.9.1 cu128을 사용합니다. RTX 4060을 포함한 Ada와
Ampere를 대상으로 구성했습니다. 호스트에 Docker, 해당 CUDA 런타임을 지원하는 NVIDIA
드라이버 및 NVIDIA Container Toolkit이 있어야 합니다. 컨테이너가 호스트 드라이버를
설치하거나 변경하지는 않습니다.

```bash
cd /path/to/soccer_ws
./scripts/posture_estimator/docker_build.sh
./scripts/posture_estimator/docker.sh --dataset /absolute/path/to/dataset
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
./scripts/posture_estimator/docker.sh --dataset /absolute/path/to/dataset -- \
  python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

# Linux 데스크톱에서 interactive skeleton viewer 사용
./scripts/posture_estimator/docker.sh --dataset /absolute/path/to/dataset --gui
```

`--gui`는 X11 socket, `DISPLAY`, 존재하는 Xauthority cookie를 전달합니다. 호스트 GUI
세션에서 실행하세요. SSH/headless 서버에서는 아래 GIF/MP4/PNG 파일 출력을 사용할 수 있습니다.
`--name`으로 컨테이너 이름, `--image`로 이미지 태그를 바꿀 수 있습니다.
스크립트는 이미 존재하는 같은 이름의 컨테이너를 자동 삭제하지 않습니다.

## 학습

학습 설정은 [`config/train.json`](config/train.json), 테스트 설정은
[`config/test.json`](config/test.json)에 따로 있습니다. 컨테이너 내부 `/posture_estimator`에서
설정 파일을 수정한 뒤 실행하면 됩니다. 실행할 때 일부만 바꾸려면 명령행 인자로 지정할 수 있습니다.
**명령행에 지정한 값 > JSON에 저장된 값 > 프로그램 기본값** 순서로 적용하며, JSON 파일 자체는 수정하지 않습니다.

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
  "rotation_randomize": true,
  "rotation_max_degrees": 20.0,
  "mocap_noise": true,
  "imu_noise": true,
  "mocap_noise_std_mm": 1.0,
  "imu_lin_noise_std_mps2": 0.01,
  "imu_rot_noise_std_degrees": 0.1,
  "pose_weight": 1.0,
  "orientation_weight": 0.01,
  "imu_orientation": "none",
  "trunk_weight": 0.01,
  "balance_weight": 0.01,
  "energy_weight": 0.1,
  "energy_noise": true,
  "energy_noise_std": 10.0,
  "resume": null
}
```

실행:

```bash
python -m posture_estimator.train
```

기본 설정 파일은 현재 작업 디렉터리의 `config/train.json`입니다. 다른 설정 파일은
`python -m posture_estimator.train --config config/my_train.json`으로 선택합니다.

예를 들어 아래 명령은 `train.json`에서 **epochs와 batch_size만** 덮어쓰고 나머지는 그대로 사용합니다.

```bash
python -m posture_estimator.train --epochs 50 --batch-size 32

# 별도 JSON을 바탕으로 learning rate와 출력 경로만 변경
python -m posture_estimator.train --config config/my_train.json \
  --learning-rate 0.0001 --output runs/experiment_02

# 노이즈 끄기: false를 직접 주거나 --no- 접두사 사용
python -m posture_estimator.train --imu-noise false --no-mocap-noise
```

JSON의 각 키를 CLI에서 사용할 수 있습니다. `batch_size`는 `--batch-size` 또는 `--batch_size`로 지정합니다.
Bool은 `--imu-noise true/false`, `--imu-noise`(true), `--no-imu-noise`(false)처럼 지정합니다.
`--train-dir /dataset/a /dataset/b`는 목록 전체를 바꾸며, `--val-dir`만 쓰면 validation 경로를 비웁니다.
`--resume null`은 JSON에 지정된 재개 경로를 해제합니다. 전체 옵션은 `--help`로 확인할 수 있습니다.

**JSON 안의 상대 경로는 해당 설정 파일이 있는 디렉터리를 기준으로 해석**합니다.
따라서 기본 파일에서 `../runs/baseline`은 `/posture_estimator/runs/baseline`입니다.
**명령행에 직접 넣은 상대 경로는 명령을 실행한 현재 디렉터리 기준**입니다.
예를 들어 `/posture_estimator`에서 `--output runs/experiment_02`를 주면
`/posture_estimator/runs/experiment_02`에 저장합니다. 두 경로 모두 컨테이너 내부 기준입니다.
절대 경로와 `~`도 사용할 수 있습니다. JSON에는 주석을 넣을 수 없습니다.

`val_dir`는 선택 사항입니다. 예를 들어 `["/dataset/Soccer_Mocap/validation_trial"]`로
지정하면 validation MPJPE가 가장 낮은 모델을 `best.pt`로 저장합니다. 빈 배열 `[]`이면
training **pose loss**가 가장 낮은 모델을 저장하며, 이때는 검증 성능에 따른 선택이 아닙니다.
임의의 NPZ 단위 random split은 수행하지 않습니다.

기본 인접 윈도우는 98% 겹칩니다. 사용자 지정 경로끼리 시간 윈도우가 겹치지 않도록
분리해야 합니다. 완전히 같은 NPZ 파일이 train/validation에 동시에 지정되면 거부하지만,
다른 파일명으로 저장된 동일 원본·겹치는 시간까지 자동 탐지하는 것은 아닙니다.
Bag 바로 위 폴더의 `70`, `100`은 이제 **energy 라벨**로 해석합니다.

학습·검증 batch 진행률은 tqdm에 표시하며 pose loss·위치 오차(mm)·방향 오차(deg), 라벨이 있는 경우
balance accuracy·energy MAE를 보여줍니다.

### 경로에서 보조 라벨 읽기

| NPZ 경로 예시 | 학습 대상 |
|---|---|
| `jogging_standby/left/rosbag2_.../*.npz` | pose + trunk + balance=`left` (0) |
| `walk_standby/right/rosbag2_.../*.npz` | pose + trunk + balance=`right` (1) |
| `walk_standby/balanced/rosbag2_.../*.npz` | pose + trunk + balance=`balanced` (2) |
| `accel-decel/10/rosbag2_.../*.npz` | pose + trunk + energy=10 |
| `jump/100/rosbag2_.../*.npz` | pose + trunk + energy=100 |
| `261026_test/rosbag2_.../*.npz` | pose + trunk; 추론에서는 네 head 모두 출력 |

`train_dir`에 여러 동작의 상위 경로를 함께 지정해도 됩니다. 한 batch 안에서 두 종류의
데이터가 섞여도 샘플별 mask로 loss를 계산합니다. 같은 bag의 모든 윈도우는 같은 라벨입니다.
분류 순서는 항상 `[left, right, balanced]`이며 checkpoint와 예측 파일에도 저장합니다.
`0`은 유효한 energy 라벨이고, 라벨 없음과 구별됩니다. 숫자 라벨은 0~100 범위여야 합니다.

현재 NPZ 경로만 사용하며 metadata에 남아 있는 예전 원본 경로는 라벨로 쓰지 않습니다.
`rosbag2_...`/`rosbag_...` 폴더 바로 위를 읽고, 일반 bag 이름은 `<label>/<bag>/*.npz`,
bag 폴더가 없는 경우 `<label>/*.npz`도 지원합니다. 파일명이나 먼 상위 폴더의 숫자를
임의로 라벨로 사용하지 않습니다. 인식되지 않는 경로 라벨은 pose와 trunk 학습만 진행하며,
시작 로그·`config.json`에서 task별 개수, 클래스별 개수, energy 값 목록을 확인할 수 있습니다.

Energy GT에는 **학습 시에만** 윈도우마다 `N(0, 10²)` 노이즈를 넣습니다.
`energy_noise`와 `energy_noise_std`로 조절하며, epoch마다 다시 샘플링합니다.
Seed와 윈도우 index로 결정하므로 batch 크기·shuffle·worker 수가 바뀌어도 같은 epoch의 노이즈는 같습니다.
0/100 근처의 GT 평균이 안쪽으로 치우치는 것을 피하려고 **노이즈 GT는 clipping하지 않습니다**.
모델의 energy 출력은 sigmoid로 0~100에 제한합니다. 학습 지표·validation·test의 energy GT는
항상 원래 라벨이고, energy 노이즈 옵션은 `train.json`에만 있습니다.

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
| `orientation_weight` | 0.01; pose loss 안의 회전행렬 MSE 가중치 |
| `trunk_weight` | 0.01; 높이 MSE + 몸통 속도 MSE 가중치 |
| `imu_orientation` | `none`; `no_yaw`로 변경 가능 |
| `pose_weight` | 1.0; 0보다 커야 함 |
| `balance_weight` | 0.01; 분류 CE 가중치, 0이면 해당 loss 비활성화 |
| `energy_weight` | 0.1; 100으로 정규화한 energy MSE 가중치 |
| `energy_noise` | true; 학습용 energy GT 노이즈 |
| `energy_noise_std` | 10.0; energy 점수 단위의 표준편차 |
| `seed` | 42 |
| `rotation_randomize` | true; 학습 입력의 센서별 부착 회전 증강 |
| `rotation_max_degrees` | 20.0; 회전각의 상한, 0~180도 |
| `mocap_noise` | 제공 train.json은 true; mocap 위치 노이즈 |
| `imu_noise` | 제공 train.json은 true; 가속도·회전 노이즈 |
| `mocap_noise_std_mm` | 1.0; 위치 XYZ 각 성분의 표준편차, mm |
| `imu_lin_noise_std_mps2` | 0.01; 가속도 XYZ 각 성분의 표준편차, m/s² |
| `imu_rot_noise_std_degrees` | 0.1; 회전벡터 XYZ 각 성분의 표준편차, 도 |

Optimizer는 AdamW입니다. `"device": "auto"`는 CUDA가 있으면 CUDA, 아니면 CPU를 사용합니다.
GPU 메모리가 부족하면 `batch_size`를 줄이세요. 데이터 로더 문제를 조사할 때는
`"num_workers": 0`으로 설정하면 원본 파일 경로가 포함된 오류를 바로 볼 수 있습니다.

출력:

```text
runs/baseline/
├── best.pt          # validation MPJPE 또는 training pose loss 기준 최적 모델
├── last.pt          # 마지막 완료 epoch; optimizer와 RNG 포함
├── config.json      # 실행 기록: 모델, 학습, 센서·segment 순서, 좌표계/정규화 설정
├── history.json     # epoch별 train/validation loss 및 지표
├── training_curves.png # loss·MPJPE·방향 오차·balance accuracy·energy MAE 그래프
├── train_files.txt  # 사용한 정확한 파일 목록
└── val_files.txt
```

출력 폴더의 `config.json`은 실행 메타데이터를 기록한 파일이며, 입력용 `config/train.json`과
다릅니다. 기존 결과를 실수로 덮어쓰지 않도록 새 학습에는 빈 `output` 경로가 필요합니다.
학습을 재개하려면 `config/train.json`의 다음 항목을 바꾼 뒤 같은 명령을 실행하세요.
`epochs`는 추가 횟수가 아니라 최종 누적 epoch 수입니다.

현재 checkpoint는 **24/32차원 입력과 네 head를 포함하는 format_version 4**입니다.
이전 checkpoint(version 1/2/3)는 입력층과 trunk head가 달라 resume/test에 사용할 수 없습니다.
`resume: null`과 새 빈 `output` 경로로 다시 학습하세요. NPZ도 schema 3으로 재생성해야 합니다.

```json
{
  "resume": "../runs/baseline/last.pt",
  "output": "../runs/baseline",
  "epochs": 200
}
```

모델 구조, optimizer, loss, seed, 회전 증강 및 Gaussian 노이즈 설정은 체크포인트에서 복원합니다.
재개 시 config의 노이즈 값을 바꿔도 체크포인트 설정을 유지합니다.
재개 중에도 `--epochs 200`, `--batch-size 32`, `--num-workers 0`, `--device cuda:0` 등 실행 옵션은 변경할 수 있습니다.
다만 체크포인트에서 복원되는 모델·optimizer·loss·증강 설정을 CLI로 다른 값으로 지정하면,
조용히 무시하지 않고 오류를 냅니다. 이를 바꾸어 새로 학습하려면 `--resume null --output runs/new_run`을 사용하세요.
노이즈 설정이 없는 기존
체크포인트는 두 노이즈를 끈 상태로 재개합니다. 재개할 때도 같은 데이터
경로를 지정하세요. 새로운 빈 output 폴더로 재개하면 history는
이어받지만 `best.pt`는 새로 실행한 epoch 중에서 선택합니다. 같은 폴더에서는 기존 best를 유지합니다.
새 학습을 시작할 때는 `resume`을 다시 `null`로 바꾸세요.

## 회전 증강과 GT yaw 정규화

`rotation_randomize`와 `rotation_max_degrees`는 train/test JSON에 각각 지정합니다.
학습의 기본값은 `true`, 테스트의 기본값은 `false`이며 **validation에는 항상 증강을 끕니다**.
테스트에서 `true`로 설정하면 부착 각도 변화에 대한 성능을 평가할 수 있습니다.

각 **NPZ 시퀀스(윈도우)와 IMU마다 독립적인 회전 Q**를 뽑고, 그 윈도우의 모든 프레임에
동일하게 적용합니다. 긴 bag 전체에 하나의 Q를 고정하는 방식은 아닙니다.
회전축은 구면에서 균일하게, 회전각은 `[0, rotation_max_degrees]`에서 균일하게 뽑습니다.
따라서 20이면 실제 회전각이 20도를 넘지 않습니다. Euler 각 각각에 ±20도를 넣는 방식이나
SO(3) 부피에 대해 균일하게 뽑는 방식과는 다릅니다.

로컬 가속도와 각속도 모두 `Q.T @ vector`로 회전합니다.
`no_yaw`에서는 `R @ Q`의 roll/pitch를 다시 구합니다. 이 기울기는 원래 yaw와 무관하므로
제외한 yaw를 다시 읽지 않고 선택된 roll/pitch만으로 계산합니다. `none`에서는 벡터만 회전합니다.
이 변환은 켜진 augmentation에만 적용하며, 입력 모드 선택 자체는 고정 열 선택입니다.
이는 같은 측정 위치에서의 부착 회전 변화에 해당하며 부착 위치 이동을 모사하지 않습니다.
학습에서는 epoch마다 새 회전을 뽑고, 테스트에서는 `seed`(기본 42)와 정렬된 윈도우 번호로
재현합니다. 같은 파일 목록과 seed라면 batch 크기나 worker 수를 바꿔도 같은 Q를 사용합니다.
회전 증강 설정과 seed는 학습 기록/테스트 `metrics.json`에도 남습니다.

GT는 모든 train/validation/test에서 **매 프레임** 다음과 같이 정규화합니다.

1. 모든 segment 위치에서 Pelvis 위치를 뺍니다.
2. `LThigh - RThigh`를 XY 평면에 투영하고 정규화하여 왼쪽 축을 구합니다.
3. `앞쪽 = 왼쪽 × 위쪽(+Z)`로 기준축을 구성합니다.
4. GT 위치를 `+X 앞, +Y 왼쪽, +Z 위` 좌표로 변환합니다.
5. 같은 yaw 변환 `A`를 mocap 방향에도 적용합니다: `R_target = A @ R_mocap`.

Mocap 데이터는 **Z-up**이어야 하고, `Pelvis`, `LThigh`, `RThigh`가 모두 필요합니다.
수평 허벅지 간격이 `1e-5 m` 미만인 프레임은 방향을 정할 수 없어 파일명과 프레임 번호를
포함한 오류를 냅니다. 이 방향은 양쪽 허벅지 segment 원점으로 정의한 방향이며, 별도 골반
orientation을 직접 측정한 값은 아닙니다. 회전은 거리와 높이를 보존합니다.

`mocap_quat`는 **xyzw 순서, segment 로컬 좌표에서 mocap/world 좌표로의 회전**으로 해석합니다.
부모 segment 기준의 상대 quaternion을 기록한 데이터라면 upstream에서 world 기준으로 변환해야 합니다.
출력 방향은 mocap이 정의한 segment 축이며, 해부학적 관절각과 동일하지 않습니다.
관절각으로 해석하려면 segment 축의 정의와 해부학적 좌표계 정렬을 확인해야 합니다.

GT에서 계산한 yaw는 **정답을 만드는 데만 사용하며 IMU 입력에는 사용하지 않습니다**.
추론 모델은 IMU 4개만으로 이 정규화 좌표의 포즈를 출력합니다. World 방향은 출력하지 않으며,
world pose로 복원하려면 별도의 heading과 Pelvis 위치가 필요합니다. 이 처리가 센서 간 reference
정렬이나 모든 부착 오차를 자동 해결하거나 임의 부착에 대한 정확도를 보장하지는 않습니다.

**이 변경 이전의 world 축 기반 체크포인트는 호환되지 않습니다.** 혼용을 거부하며,
`resume: null`과 새 `output` 경로로 다시 학습해야 합니다. 기존 NPZ는 위의 좌표계 조건과 아래
gyro/quaternion 계약을 만족하면 재생성할 필요가 없습니다. GT, 예측 저장, 시각화, loss, MPJPE는 같은 정규화 좌표계를 사용합니다.
따라서 기존 world 축 MPJPE와 직접 비교할 수 없습니다.

## Gaussian 위치·가속도·회전 노이즈

노이즈 구현은 `posture_estimator/noise.py`에 있습니다. `train.json`과 `test.json`에서
`mocap_noise`, `imu_noise`를 각각 켜고 끌 수 있습니다. 제공 학습 config는 둘 다 `true`,
테스트 config는 둘 다 `false`입니다. 키를 생략한 기존 config는 둘 다 `false`로 동작합니다.
**Validation에는 두 노이즈를 항상 끕니다.** 표준편차를 0으로 두면 해당 성분만 끌 수도 있습니다.

`transforms.py`의 윈도우별 offset 방식처럼, 각 **윈도우·segment/IMU별로 독립적인 offset**을
뽑고 윈도우 안의 모든 프레임에 같은 값을 적용합니다. 프레임별 백색 잡음은 아닙니다.
학습에서는 epoch마다 다시 뽑으며 테스트에서는 `seed`와 정렬된 윈도우 번호로 재현됩니다.
같은 파일 목록·seed라면 batch 크기·worker 수에 영향을 받지 않습니다. 세 노이즈의 난수
스트림도 분리해 mocap 토글을 바꿔도 IMU 노이즈는 그대로 유지됩니다. 원본 NPZ는 수정하지 않습니다.

- **Mocap:** yaw 정규화가 끝난 GT의 각 segment XYZ에 평균 0 Gaussian offset을 더합니다.
  `mocap_noise_std_mm: 1.0`은 각 축 표준편차 1mm이며 내부에서는 m로 변환합니다.
  Pelvis는 0으로 유지하고, 노이즈를 넣은 위치로 yaw를 다시 계산하지 않습니다.
  윈도우 내 offset이 일정하므로 GT의 프레임 간 변화량은 유지됩니다.
  이 옵션은 XYZ에만 적용하며 mocap orientation GT는 바꾸지 않습니다.
- **IMU 가속도:** 평균 0 Gaussian offset을 센서 로컬 XYZ에 더합니다.
  `imu_lin_noise_std_mps2`를 NPZ의 `feature_acc_divisor`로 나눈 값을 센서별 가속도 열에 적용합니다.
- **IMU 회전:** `w ~ N(0, sigma² I)`, `Q = exp([w]×)`를 사용합니다.
  `imu_rot_noise_std_degrees`는 회전벡터 각 성분의 표준편차이며 회전각의 상한은 아닙니다.
  `no_yaw`에서 `R @ Q`의 roll/pitch에만 적용합니다. 로컬 가속도·각속도는 회전 오차 때문에
  변경하지 않습니다. `none`에서는 orientation 노이즈가 적용되지 않습니다.
  별도의 gyro Gaussian 노이즈는 추가하지 않습니다.

`rotation_randomize`는 부착축 변경으로 로컬 가속도·각속도·기울기를 함께 바꿉니다.
`imu_noise`는 가속도 측정 offset과 orientation 추정 오차를 각각 추가합니다.
둘을 켜면 부착 증강 다음에 Gaussian 노이즈를 적용합니다. Trunk GT는 이 노이즈로 바꾸지 않습니다.

`mocap_noise: true`이면 loss는 노이즈 GT를 사용합니다. 학습·테스트의 대표 MPJPE와
시각화 GT는 노이즈를 넣기 전 정규화 GT를 사용하며, 노이즈 GT 기준 오차는
`noisy_target_metrics`에 별도로 기록합니다. 따라서 테스트에서 mocap 노이즈만 켜면
모델 입력/예측은 같고, loss와 `noisy_target_metrics`만 달라집니다.
`noise_augmentation`, `metrics_target`, `loss_target`으로 사용한 조건을 확인할 수 있습니다.
테스트에서 `save_predictions: true`이면 원래 `target_pose`와 별도로 `noisy_target_pose`도
저장합니다. 시각화에서 겹친 윈도우를 합칠 때는 원래 GT를 사용합니다.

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
  "rotation_randomize": false,
  "rotation_max_degrees": 20.0,
  "mocap_noise": false,
  "imu_noise": false,
  "mocap_noise_std_mm": 1.0,
  "imu_lin_noise_std_mps2": 0.01,
  "imu_rot_noise_std_degrees": 0.1,
  "seed": 42,
  "save_predictions": false,
  "visualize": false,
  "visualize_orientation": true,
  "orientation_arrow_length_m": 0.06,
  "visualization_output": null,
  "visualize_max_frames": 500,
  "visualize_max_sequences": 5,
  "up_axis": "z"
}
```

컨테이너 내부 `/posture_estimator`에서 실행합니다.

```bash
python -m posture_estimator.test
```

기본 설정 파일은 `config/test.json`입니다. 다른 설정 파일은
`python -m posture_estimator.test --config config/my_test.json`으로 선택합니다.
테스트도 같은 규칙으로 명령행에 지정한 값만 덮어쓸 수 있습니다.

```bash
python -m posture_estimator.test --batch-size 32 --no-visualize \
  --checkpoint runs/baseline/best.pt --output runs/test_02 \
  --visualization-output runs/test_02/overlay.mp4
```

`--visualization-output null`로 JSON의 영상 저장 경로를 해제할 수 있습니다.
학습과 마찬가지로 JSON 안의 상대 경로는 설정 파일이 있는 디렉터리를 기준으로 해석하며,
CLI 상대 경로는 현재 작업 디렉터리를 기준으로 해석합니다. `output`에는 빈 디렉터리를 지정해야 합니다.

`"visualize": true`로 설정하면 첫 번째 bag의 **GT 파랑 / IMU 예측 주황**을
**3D·정면·측면·위쪽의 4개 화면**에 함께 표시합니다. 재생/일시정지 버튼과 프레임 slider가
있으며 3D 화면은 마우스로 시점을 회전할 수 있습니다. 모든 영상과 그래프를 저장한 후 GUI를 엽니다.
정규화된 포즈는 Z-up이므로 `"up_axis": "z"`를 사용하세요.
이 옵션은 카메라 방향만 바꾸며 Y-up 원본 데이터를 Z-up으로 변환하지 않습니다.

`visualize_orientation: true`이면 각 segment 원점에 **작고 얇은 X/Y/Z 축 화살표**도 표시합니다.
방향 역시 GT는 파랑, 예측은 주황입니다. X축 길이는 `orientation_arrow_length_m`(기본 0.06m),
Y/Z축은 각각 그 길이의 80%/60%입니다. 표시를 끄려면 `false`로 바꾸세요.
화살표는 segment 회전행렬의 축을 표시하며, 이웃 segment를 잇는 뼈 방향과는 구별됩니다.
무효 quaternion의 GT 화살표는 숨기고, 모델의 예측 화살표는 표시합니다.

시각화는 정렬된 테스트 파일 순서에서 **서로 다른 bag 최대 5개**를 선택하고,
**bag마다 최대 500개 고유 timestamp**를 사용합니다. Bag이 5개보다 적으면 있는 만큼만 저장합니다.
`"visualize_max_sequences": 5`로 개수, `"visualize_max_frames": 1500`으로 길이를 바꿀 수 있습니다.
같은 bag의 여러 윈도우를 별도 영상으로 세지 않으며, 겹친 timestamp의 위치 예측은 평균합니다.
방향은 회전행렬을 평균한 뒤 SVD로 SO(3)에 투영하여 직교성과 determinant +1을 유지합니다.
같은 bag의 여러 body/group 또는 중복 export가 있으면 처음 만난 directory/group 하나만 표시합니다.
서로 다른 bag의 timestamp는 합치지 않습니다. 특정 동작을 보고 싶으면 그 bag 경로를
`test_dir`로 지정하세요. **평가 지표는 시각화 개수·길이와 관계없이 모든 테스트
윈도우를 사용**하며, 같은 timestamp도 각 윈도우에 나타난 횟수만큼 집계합니다.

GUI가 없는 서버에서는 `config/test.json`의 다음 항목을 바꾼 뒤 같은 테스트 명령을 실행해
파일로 저장합니다.

```json
{
  "output": "../runs/test_export",
  "visualize": false,
  "visualization_output": "../runs/test_export/overlay.mp4",
  "visualize_max_frames": 500,
  "visualize_max_sequences": 5
}
```

`.png`는 첫 프레임, `.gif`는 Pillow 애니메이션, `.mp4`는 ffmpeg 동영상을 저장합니다.
위 설정이면 `overlay.mp4`, `overlay_02.mp4`, …, `overlay_05.mp4`가 생성됩니다.
`visualization_output`은 첫 영상의 파일 경로이며, 나머지는 같은 위치에 번호를 붙입니다.
`visualize: false`여도 `visualization_output`을 지정하면 영상과 그래프를 모두 저장합니다.
`visualize: true`, `visualization_output: null`이면 영상 파일 없이 그래프 저장과 첫 bag의 GUI만 실행합니다.
Docker에는 필요한 의존성이 포함되어 있습니다. 동영상 출력은 timestamp 간격의 중앙값으로
재생하므로 누락 구간이 있으면 실제 경과 시간과 재생 시간은 달라질 수 있습니다.

테스트 출력:

- `metrics.json`: 전체·하체 평균 segment 위치 오차 `mpjpe_mm`, `lower_body_mpjpe_mm`,
  좌표별 RMSE, segment별 오차, 평가 개수, 스키마. Pelvis는 전체·하체 평균에서 제외합니다.
  방향은 `orientation_error_deg`, `lower_body_orientation_error_deg`,
  `per_segment_orientation_deg`와 유효 평가 개수로 기록합니다. 두 회전 사이의 최단 회전각(deg)을
  사용하며, 방향 GT가 유효한 프레임·segment만 집계합니다. 방향의 전체 평균에는 Pelvis도 포함됩니다.
- `test_files.txt`: 사용한 테스트 파일 목록.
- `head_predictions.csv`: `save_predictions`와 무관하게 모든 테스트 윈도우의 balance 분류·세 클래스
  확률과 energy 예측을 저장합니다. 원본 파일·시간 범위·task·존재하는 GT도 함께 기록합니다.
  GT가 없는 head도 예측은 출력하며, 그 head의 GT 칸은 비워 둡니다.
- `predictions/*.npz`: `"save_predictions": true` 설정 시 `pred_pose`, `target_pose`, `time_ns`,
  `segment_names`, `source_file`, `target_transform_json`. Pose shape은 `[T,J,3]`, 단위는 m입니다.
  `pred_orientation`, `target_orientation`은 `[T,J,3,3]` 회전행렬이며,
  `orientation_valid`는 `[T,J]` GT 유효 mask입니다. 무효 GT 행렬은 identity로 채워집니다.
  `mocap_noise: true`이면 `noisy_target_pose`도 포함합니다.
  또한 `balance_logits`, `balance_probabilities`, `pred_balance`, `pred_energy`, `balance_classes`,
  `balance_target`(-1이면 없음), `energy_target`, `energy_mask`를 저장합니다.
  Energy GT는 `energy_mask=true`인 경우에만 유효합니다.
- `preview.npz`, `preview_02.npz`, …: bag별 timestamp 중복을 합친 pose, 상대 시간 `time`,
  원본 `time_ns`, `target_transform_json`, 원본 metadata `source_json`.
  같은 프레임의 `pred_orientation`, `target_orientation`, `orientation_valid`도 저장합니다.
- `visualizations/01_<bag명>/` 등의 bag별 폴더:
  - `error_over_time.png`: 시간별 전체·하체 평균 위치 오차(mm), pelvis 제외.
  - `per_segment_error.png`: 해당 clip의 segment별 평균 위치 오차(mm), pelvis 제외.
  - `orientation_error.png`: 시간별·segment별 방향 오차(deg), 유효 GT만 사용하고 Pelvis 포함.
  - `foot_xyz.png`: 좌우 발의 XYZ GT/예측 궤적(m). 골반 상대·yaw 정규화 좌표이며 세계 좌표의 이동 경로는 아닙니다.
- `visualizations/per_segment_error_all_test.png`: 모든 테스트 윈도우의 segment별 오차.
- `visualizations/training_curves.png`: 평가한 checkpoint에 저장된 epoch까지의 train/validation
  loss·전체/하체 MPJPE·방향 오차·방향 loss·balance accuracy·energy MAE. Validation 기록이 없으면 train만 표시합니다. 전체 학습 이력은 train의
  `output/training_curves.png`에서 확인합니다.
- `visualizations/manifest.json`: 선택된 bag·group·원본 디렉터리, 프레임 수, 시간 범위, 생성 파일 경로.

위 시각화 파일은 `visualize: true` 또는 `visualization_output` 지정 시 생성합니다.
Bag별 그래프는 중복 timestamp를 합치고 예측을 평균한 **짧은 clip**의 결과이므로,
전체 테스트 윈도우를 중복 포함 집계한 `metrics.json` 및 전체 테스트 막대그래프와 수치가 다를 수 있습니다.
GT는 항상 노이즈 주입 전의 정규화 GT입니다. 학습 곡선에서는 train의 augmentation/dropout 및
GT 노이즈가 켜져 있을 수 있으므로 clean validation 곡선과 학습 조건이 다릅니다.

`metrics.json`에는 `balance_accuracy`(0~1), `balance_balanced_accuracy`(GT가 있는 클래스별 recall의 평균),
3×3 confusion matrix(행=GT, 열=예측), `energy_mae`/`energy_rmse`(0~100 점수 단위),
각 task의 평가 윈도우 수도 기록합니다. 각 head의 지표는 해당 GT가 있는 윈도우만 사용하며,
해당 task의 GT가 하나도 없으면 지표는 `null`입니다. 윈도우가 겹쳐도 보조 지표는 윈도우별로 집계합니다.

Overlay 영상과 인터랙티브 뷰어 상단에는 balance 예측 클래스/확률과 energy 예측 점수(0~100)를
색상 박스로 표시합니다. LEFT는 보라, RIGHT는 분홍, BALANCED는 초록, energy는 주황입니다.
윈도우 예측을 해당 프레임에 배정하고, 겹치는 구간은 balance 확률과 energy 점수를 평균합니다.
이는 표시용 집계이며 평가 지표는 바꾸지 않습니다. `preview*.npz`에도 프레임별
`balance_probabilities`, `balance_classes`, `pred_energy`를 저장합니다.

여기서 MPJPE라는 키는 편의를 위한 이름이며 측정 대상은 **해부학적 관절 중심이 아닌
mocap segment 원점**입니다. 스켈레톤 연결선 역시 이 원점 사이를 잇는 표시용 graph입니다.

## 모델과 loss

```text
x [B,T,D], D=24(none) 또는 32(no_yaw)
  → Linear(D,512) + ReLU + Dropout
  → 2-layer BiLSTM (hidden=512 each direction)
  → shared features [B,T,1024]
      ├─ pose Linear head → XYZ + 6D rotation
      │     ├─ pelvis-relative, yaw-normalized XYZ [B,T,J,3]
      │     └─ 6D → SO(3) rotation matrices [B,T,J,3,3]
      ├─ trunk Linear head → [height_m, vx_mps, vy_mps, vz_mps] [B,T,4]
      └─ mean over time → [B,1024]
          ├─ balance Linear head → logits [B,3] → softmax / argmax
          └─ energy Linear head → 100 × sigmoid → score [B]
```

`model.py`의 `backbone`, `pose_head`, `balance_head`, `energy_head`, `trunk_head`를 분리했습니다.
모든 head가 한 번의 forward에서 동시에 출력되며, 경로 라벨은 **loss mask로만** 쓰입니다.
라벨이나 동작명을 네트워크 입력으로 주거나 action별로 energy를 추가 scaling하지 않습니다.
Pelvis를 제외한 J−1개의 XYZ를 예측하고 Pelvis 위치에는 정확한 0을 삽입합니다.
방향은 **Pelvis를 포함한 J개 segment 모두** 예측합니다. pose head의 선형 출력 크기는
`3*(J-1) + 6*J`입니다. 회전은 두 3D 벡터를 직교화하는 6D 표현을 사용하며,
마지막에 직교 회전행렬로 변환합니다. Quaternion의 `q`와 `-q`가 같은 회전인 문제를 피합니다.

기본 loss는 Pelvis를 제외한 좌표의 MSE입니다.

```text
L_position = mean((pred_xyz - gt_xyz)^2)                       # m²
L_velocity = mean(((pred[t]-pred[t-1]) / dt
                 - (gt[t]-gt[t-1]) / dt)^2)                    # (m/s)²
L_orientation = mean((R_pred[valid] - R_gt[valid])^2)          # dimensionless chordal MSE
L_pose = L_position + velocity_weight * L_velocity + orientation_weight * L_orientation
L_balance = CE(balance_logits[balance_mask], balance_GT[balance_mask])
L_energy = mean(((energy_pred[energy_mask] - energy_GT_noisy[energy_mask]) / 100)^2)
L_trunk = MSE(height_m) + MSE(body_vx_vy_vz_mps)
L = pose_weight * L_pose + balance_weight * L_balance + energy_weight * L_energy + trunk_weight * L_trunk
dt = 1 / sample_rate_hz
```

위치는 전체 batch, 방향은 `mocap_orientation_valid=true`인 프레임·segment만 평균합니다.
방향 GT가 없는 batch는 방향 loss를 0으로 두고, 학습 epoch 전체에 유효 방향 GT가 없는데
`orientation_weight > 0`이면 오류를 냅니다. 보조 loss는 해당 라벨이 있는 샘플만 평균합니다. 라벨이 없는 보조 head는
그 batch의 gradient가 `None`이므로 AdamW의 momentum/weight decay로도 갱신되지 않습니다.
두 보조 loss를 각각 작은 초기 가중치로 시작하도록 설정했습니다. Pose와 보조 task의 실제 성능을
확인하며 조절하세요. `best.pt` 선택은 계속 pose 성능을 우선합니다.
Epoch 로그의 위치/velocity loss는 전체 윈도우 평균, `loss_orientation`은 유효 방향 GT 개수로
가중한 평균, balance/energy loss는 해당 라벨의 윈도우 평균입니다. `loss_pose`, `loss_total`은
이 평균들의 가중합입니다. 해당 방향/보조 GT가 없으면 개별 loss는 `null`입니다.

추론 코드에서 반환값은 다음처럼 사용합니다. `inputs`는 선택된 `[B,T,24]` 또는 `[B,T,32]` IMU tensor입니다.

```python
model.eval()
with torch.inference_mode():
    outputs = model(inputs)
    pose = outputs["pose"]                       # [B,T,J,3]
    orientation = outputs["orientation"]         # [B,T,J,3,3], segment → normalized frame
    balance_prob = outputs["balance_logits"].softmax(dim=-1)  # [B,3]
    balance_class = balance_prob.argmax(dim=-1)   # 0=left, 1=right, 2=balanced
    energy = outputs["energy"]                   # [B], 0~100
    trunk = outputs["trunk_motion"]              # [B,T,4], height(m), body vx/vy/vz(m/s)
```

`velocity_weight=0`이 기본입니다. 양수로 설정하면 yaw 정규화 좌표에서의 GT 변화율까지 맞춥니다.
World 좌표계에서의 관절 속도나 사람이 방향을 전환하는 yaw 각속도를 맞추는 loss는 아닙니다.
Mocap segment orientation loss는 사용하지만 해부학적 bone-length 제약이나 FK loss는 넣지 않았습니다.
BiLSTM은 윈도우 전체를 사용하므로 각 프레임에 미래 문맥이 들어갑니다. 무지연 causal 추론 모델은 아닙니다.

## Trunk 높이·속도

높이 GT는 mocap `Trunk` 원점의 world z이며 바닥은 world z=0입니다.
속도 GT는 world Trunk 위치를 시간 미분한 다음 `R_trunk_to_world.T`로 몸통 좌표계에 옮깁니다.
회전된 위치를 미분하지 않습니다. 실제 x/y/z 축 방향은 mocap Trunk orientation의 로컬 축 정의를 따릅니다.
몸통 원점을 예측하며, 분절 질량을 합산한 전신 CoM GT를 대신 사용하지 않습니다.

미분은 bag 전체에서 윈도우 분할 전에 수행합니다. 유효 위치의 연속 구간 안에서 중앙 차분,
양끝에서 단측 차분을 사용하고 결측 구간을 가로질러 계산하지 않습니다.
높이와 속도는 별도 mask를 사용합니다. Trunk orientation이 무효여도 위치가 유효하면 높이 GT는 유지합니다.
`trunk_weight > 0`일 때 Trunk segment가 필요하며, epoch 전체에 높이 또는 속도 GT가 없으면 오류로 알립니다.

`metrics.json`에는 `trunk_height_m_mae`, `trunk_height_m_rmse`,
`trunk_vx_mps_mae`/`trunk_vy_mps_mae`/`trunk_vz_mps_mae` 및 각 RMSE,
`trunk_velocity_mps_mae`(3개 속도 성분의 평균 절대오차), 유효 프레임 수를 저장합니다.
`predictions/*.npz`와 `preview*.npz`에 `pred_trunk_motion`, `target_trunk_motion`,
`trunk_motion_valid`([T,4])를 함께 저장합니다.

영상·인터랙티브 뷰어 상단에 높이와 몸통 속도 vx/vy/vz를 **GT(파란색)·예측(주황색)** 두 줄로 표시합니다.
포즈가 골반 상대 좌표이므로 각 바닥 z는 **화면의 GT Trunk z − GT 높이**, **화면의 예측 Trunk z − 예측 높이**입니다.
3D에는 두 색의 반투명 평면, z축이 포함된 투영도에는 GT 실선·예측 점선을 그립니다.
유효하지 않은 GT 성분은 `N/A`로 표시하고, 높이 GT가 없는 프레임에서는 GT 바닥을 숨깁니다.
Pose와 orientation 화살표는 유지합니다.
각 bag의 `visualizations/NN_<bag>/trunk_motion.png`에는 높이·vx·vy·vz의 GT/예측 곡선을 저장합니다.

## NPZ 계약

`allow_pickle=False`, schema 3만 읽습니다. 원래 quaternion·가속도·각속도는 별도 배열로 보존합니다.
입력용 `x`는 항상 36열이며 센서 순서는 LThigh, RThigh, LShank, RShank입니다.

```text
x [T,36] = 각 센서의 [ax,ay,az]/acc_divisor + [gx,gy,gz] + [roll,pitch,yaw]
no_yaw: x[:, 0:8, 9:17, 18:26, 27:35에 해당하는 열] → [T,32]
none: 각 센서 블록의 앞 6열만 선택                      → [T,24]
y: pelvis-relative segment XYZ                        → [T,3J]
orientation target: A_yaw @ R(mocap_quat xyzw)          → [T,J,3,3]
trunk_motion: world height + body velocity              → [T,4]
```

위치·방향 target에는 동일한 mocap yaw 정규화를 적용합니다. Trunk GT에는 이 변환을 적용하지 않습니다.
입력 열 선택에는 삼각함수나 좌표변환을 사용하지 않습니다. 선택 후 켜진 augmentation만 적용합니다.
필수 배열은 `x`, `y`, `time_ns`, `imu_names`, `segment_names`, `sample_rate_hz`, `metadata_json`,
`gyro`, `gyro_valid`, `imu_valid`, `imu_orientation_valid`, `mocap_valid`, `mocap_quat`,
`mocap_orientation_valid`, `trunk_motion`, `trunk_motion_valid`입니다.
선택한 입력의 finite 값·유효 mask, segment 순서, 단위, 시간 간격, 저장 규칙을 검사합니다.
IMU orientation 전체 제외 시 그 값과 유효 mask는 입력의 합격/탈락에 사용하지 않습니다.
Mocap orientation과 trunk의 무효 GT는 각각 loss와 지표에서 제외합니다.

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
편입하지 않고 PyTorch 기본 모듈로 새로 작성했습니다. 입력은 자체 NPZ, 출력은 segment XYZ와 방향이며,
원 논문의 SMPL 회전 출력·FK·회전 보정·사전학습 파이프라인을 재현한 모델은 아닙니다.
논문의 성능 수치를 이 구현의 성능으로 간주하지 않습니다.

회전 출력은 [Zhou et al., CVPR 2019, On the Continuity of Rotation Representations in Neural Networks](https://arxiv.org/abs/1812.07035)의
6D 표현을 참고하여 독립 구현했습니다. 특정 축 방향으로 수렴할지와 실제 오차는 수집 데이터로 검증해야 합니다.
