#!/bin/sh
set -e

# /posture_estimator에서 실행: ./scripts/auto_train_resume.sh 
# 기존 25 epoch에서 26~100 epoch를 이어서 학습합니다.
# 모델/옵티마이저/손실/증강 설정은 last.pt에서 복원합니다.
# 기존 train 폴더의 last.pt, best.pt, history.json은 이어서 갱신됩니다.
# 테스트 결과는 test_100epochs에 저장됩니다.
EPOCHS=100



# lr=3e-4, wd=3e-4, velocity_weight=3e-3, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --resume ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/last.pt --output ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train --epochs "$EPOCHS"
python -m posture_estimator.test --output "./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs" --checkpoint ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output "./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs/overlay.mp4"

# lr=3e-4, wd=3e-4, velocity_weight=1e-3, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --resume ./runs/multiheadV3/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/last.pt --output ./runs/multiheadV3/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train --epochs "$EPOCHS"
python -m posture_estimator.test --output "./runs/multiheadV3/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs" --checkpoint ./runs/multiheadV3/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output "./runs/multiheadV3/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs/overlay.mp4"

# lr=3e-4, wd=3e-4, velocity_weight=3e-4, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --resume ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/last.pt --output ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train --epochs "$EPOCHS"
python -m posture_estimator.test --output "./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs" --checkpoint ./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output "./runs/multiheadV3/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test_100epochs/overlay.mp4"
