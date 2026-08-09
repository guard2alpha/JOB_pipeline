#!/bin/bash
# 4단계 파이프라인을 순서대로 실행한다.
#   CPU(로그인 노드) 기본값: 영상 2개 데모, 약 10분
#   GPU 노드에서는 --limit-videos 0 / --epochs 20 등으로 키우면 된다.
set -e
cd "$(dirname "$0")"

CAMTRAP=$HOME/miniconda3/envs/camtrap/bin/python   # timm, torch 2.5
JOB2=$HOME/miniconda3/envs/JOB2/bin/python         # mmdet 3.3, torch 2.1
export HF_HOME=/gpfs/home1/uosai05/JOB/hf_cache

EPOCHS=${EPOCHS:-5}
VIDEOS=${VIDEOS:-2}
STRIDE=${STRIDE:-10}

echo "=============== STEP 1: 크롭 데이터셋 ==============="
$CAMTRAP step1_make_crops.py

echo "=============== STEP 2: 분류기 학습 ================"
$CAMTRAP step2_train_classifier.py --epochs "$EPOCHS"

echo "=============== STEP 3: 탐지 ======================="
$JOB2 step3_detect.py --limit-videos "$VIDEOS" --frame-stride "$STRIDE"

echo "=============== STEP 4: 분류 + 집계 ================"
$CAMTRAP step4_classify.py

echo
echo "완료. 결과: $(pwd)/work/results.json"
