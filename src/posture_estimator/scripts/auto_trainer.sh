#!/bin/sh
set -e

# /posture_estimator에서 ./scripts/auto_trainer.sh 실행
# 세 조합을 새로 학습한 뒤 각각 best.pt로 테스트합니다.
# 명시하지 않은 설정은 현재 config/train.json 및 config/test.json을 따릅니다.
# 기존 결과가 있는 경로는 덮어쓰지 않으며, 오류 시 중단합니다.

# lr=3e-4, wd=3e-4, velocity_weight=3e-3, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --imu_orientation no_yaw --resume null --learning_rate 3e-4 --weight_decay 3e-4 --velocity_weight 3e-3 --orientation_weight 1e-2 --balance_weight 1e-2 --energy_weight 1e-2 --dropout 0.1 --hidden_size 256 --embedding_size 256 --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train
python -m posture_estimator.test --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test --checkpoint ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test/overlay.mp4

# lr=3e-4, wd=3e-4, velocity_weight=1e-3, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --imu_orientation no_yaw --resume null --learning_rate 3e-4 --weight_decay 3e-4 --velocity_weight 1e-3 --orientation_weight 1e-2 --balance_weight 1e-2 --energy_weight 1e-2 --dropout 0.1 --hidden_size 256 --embedding_size 256 --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train
python -m posture_estimator.test --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test --checkpoint ./runs/V4_noyaw/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw1e-3_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test/overlay.mp4

# lr=3e-4, wd=3e-4, velocity_weight=3e-4, dropout=0.1, hidden=embedding=256
python -m posture_estimator.train --imu_orientation no_yaw --resume null --learning_rate 3e-4 --weight_decay 3e-4 --velocity_weight 3e-4 --orientation_weight 1e-2 --balance_weight 1e-2 --energy_weight 1e-2 --dropout 0.1 --hidden_size 256 --embedding_size 256 --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train
python -m posture_estimator.test --output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test --checkpoint ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/train/best.pt --visualization_output ./runs/V4_noyaw/lr3e-4_wd3e-4_vw3e-4_ow1e-2_bw1e-2_ew1e-2_do0.1_h256_e256/test/overlay.mp4
