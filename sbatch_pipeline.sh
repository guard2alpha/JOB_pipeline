#!/bin/bash
#SBATCH --nodes=1
#SBATCH --partition=gpu4
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --job-name=camtrap_pipe
#SBATCH -o /gpfs/home1/uosai05/JOB/pipeline/work/slurm.%j.out
#SBATCH -e /gpfs/home1/uosai05/JOB/pipeline/work/slurm.%j.err
#
#   sbatch pipeline/sbatch_pipeline.sh
#
# GPU 노드에서는 전체 영상 · EfficientNetV2-S · 더 많은 epoch 로 돌린다.
# 계산 노드가 오프라인이면 로그인 노드에서 미리 가중치를 받아두어야 한다:
#   HF_HOME=/gpfs/home1/uosai05/JOB/hf_cache ~/miniconda3/envs/camtrap/bin/python -c \
#     "import timm; timm.create_model('tf_efficientnetv2_s.in21k_ft_in1k', pretrained=True)"

module load cuda/11.8.0

cd /gpfs/home1/uosai05/JOB/pipeline
CAMTRAP=$HOME/miniconda3/envs/camtrap/bin/python
JOB2=$HOME/miniconda3/envs/JOB2/bin/python
export HF_HOME=/gpfs/home1/uosai05/JOB/hf_cache

set -e
$CAMTRAP step1_make_crops.py --img-size 384

$CAMTRAP step2_train_classifier.py \
    --model tf_efficientnetv2_s.in21k_ft_in1k \
    --epochs 30 --bs 32 --workers 8

$JOB2 step3_detect.py --limit-videos 0 --frame-stride 5

$CAMTRAP step4_classify.py --bs 64

echo "완료: $(pwd)/work/results.json"
