# Detector → Classifier 2단 파이프라인

Cascade R-CNN 이 **위치**를 찾고, EfficientNet 이 **종**을 판정한다.
두 단계는 COCO 형식 json 파일 하나로만 대화하므로 서로 독립적으로 교체·재학습할 수 있다.

```
프레임 이미지
   │
   ├─ step3_detect.py    (JOB2 env / mmdet)    → detections.json   [bbox + score]
   │                                                  │
   └─ step1_make_crops.py (camtrap env)  ─────────────┤
          │  기존 탐지 결과에서 크롭 잘라내기          │
          ↓                                           │
      crops/{train,val}/<class>/*.jpg                 │
          │                                           │
      step2_train_classifier.py (camtrap env)         │
          ↓                                           ↓
      classifier.pt  ──────────────→  step4_classify.py (camtrap env)
                                              ↓
                                        results.json
                                   [검출별 종 + 영상별 최종 판정]
```

## 왜 두 단계로 나눴나

- **불균형 대응이 쉬워진다.** 원본은 배경:희소종이 883:1 이라 탐지기 안에서 종까지
  구분시키면 삵 1장 보려고 배경 883장을 같이 돌려야 한다. 크롭 단계로 빼면
  클래스별 상한·가중 샘플러로 균형을 직접 맞출 수 있다.
- **환경 충돌을 피한다.** mmdet 은 torch 2.1(JOB2), timm 은 torch 2.5(camtrap) 라
  한 프로세스에 못 넣는다. json 으로 끊으면 문제가 되지 않는다.
- **각 단계를 따로 갈아끼울 수 있다.** 탐지기를 YOLO 로 바꾸든 분류기를 v2 로 바꾸든
  json 스키마만 지키면 나머지는 건드릴 필요가 없다.

## 실행

```bash
cd /gpfs/home1/uosai05/JOB/pipeline
bash run_all.sh            # 4단계 전부 (CPU 기준 약 10분, 영상 2개 데모)
```

또는 단계별로:

```bash
CAMTRAP=~/miniconda3/envs/camtrap/bin/python
JOB2=~/miniconda3/envs/JOB2/bin/python
export HF_HOME=/gpfs/home1/uosai05/JOB/hf_cache

$CAMTRAP step1_make_crops.py                        # 크롭 데이터셋 생성
$CAMTRAP step2_train_classifier.py --epochs 5       # 분류기 학습
$JOB2    step3_detect.py --limit-videos 3           # 탐지
$CAMTRAP step4_classify.py                          # 분류 + 영상 단위 집계
```

산출물은 전부 `work/` 아래에 쌓인다.

## 단계별 요점

### step1 — 크롭 데이터셋
`camtrap_pro/report_full_run2/detections_run2_coco.json` (기존 탐지 결과) 의 bbox 로
`DATA_IMAGE_FRAME/` 프레임을 잘라 클래스 폴더 구조로 저장한다.

- bbox 를 1.3배 확장 후 **정사각형**으로 자른다 — 리사이즈 때 종횡비가 안 찌그러지게
- **train/val 을 영상 단위로 분할** — 같은 영상의 연속 프레임이 양쪽에 나뉘면
  거의 같은 사진을 시험 문제로 내는 셈이라 val 정확도가 허수가 된다
- 클래스당 상한(`--cap`) — duck 이 전체의 88%라 상한 없이는 "무조건 duck" 모델이
  정확도 88%를 받아버린다

### step2 — 분류기 학습
모델 교체는 `--model` 문자열 하나뿐이다:

| 모델 | 파라미터 | 비고 |
|---|---|---|
| `efficientnet_b0.ra_in1k` | 4M | 기본값. CPU 에서도 학습됨 |
| `tf_efficientnet_b3.ns_jft_in1k` | 12M | v1 계열 중 가장 강함 |
| `tf_efficientnetv2_s.in21k_ft_in1k` | 21M | v2. 384px 권장, GPU 필요 |

- 역빈도 `WeightedRandomSampler` 로 희소 클래스를 자주 뽑는다
- backbone lr 은 head 의 1/10 — 사전학습 특징이 초반 gradient 에 망가지지 않게
- 야간 IR 대응으로 `RandomGrayscale(p=0.3)`
- 저장 기준은 전체 정확도가 아니라 **balanced accuracy** (클래스별 정확도의 평균)

### step3 — 탐지
기본값은 **COCO 사전학습 Cascade R-CNN** 이라 별도 학습 없이 바로 돌아간다.
COCO 80클래스 중 동물 10종만 남겨 전부 `animal` 하나로 합친다(종 구분은 분류기 담당).

직접 학습한 가중치로 바꾸려면:
```bash
$JOB2 step3_detect.py --config ../models/cascade_rcnn_fpn.py --checkpoint <경로>.pth
```

### step4 — 분류 + 집계
검출별 종 판정 후, **영상 단위로 확률을 탐지점수 가중평균**해서 영상 하나에 종 하나를 정한다.
카메라트랩은 한 영상에 보통 한 종만 나오므로 프레임별 답을 그대로 쓰는 것보다 안정적이다.

## 알아둘 것 (중요)

**현재 분류기의 라벨은 정답이 아니라 이전 탐지 모델이 만든 pseudo-label 이다.**
step1 이 `detections_run2_coco.json` 의 예측 클래스를 그대로 학습 라벨로 쓰기 때문에,
분류기는 "이전 모델을 흉내내도록" 학습된다. 파이프라인 구조를 익히는 목적에는 문제없지만
실제 성능을 논하려면 사람이 검수한 라벨로 step1 을 다시 돌려야 한다.

현재 데이터로 만들어지는 클래스는 5개(dove, duck, heron_egret, pheasant, small_songbird)뿐이다.
로컬 `DATA_IMAGE_FRAME/` 에 209개 영상(대부분 조류)만 있어서 그렇다. 포유류까지 넣으려면
해당 영상의 프레임을 추출해 `DATA_IMAGE_FRAME/` 에 추가하면 step1 이 자동으로 잡는다.

`camtrap_pro/dino_meta.json` 이 가리키는 21클래스 39,439장 크롭 데이터셋(Kaggle) 을
가져올 수 있다면 step1 을 건너뛰고 그걸 바로 step2 에 넣는 게 훨씬 낫다.
