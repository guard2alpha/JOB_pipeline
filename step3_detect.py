"""STEP 3 — Cascade R-CNN 으로 프레임에서 동물 위치를 찾아 COCO json 으로 저장.

★ 이 단계만 mmdet 환경(JOB2)에서 돌린다. 분류기(timm)와 torch 버전이 달라
  한 프로세스에 못 넣기 때문. 두 단계는 json 파일 하나로만 대화한다.
  파이프라인을 파일 단위로 끊어두면 이런 환경 충돌이 문제가 되지 않는다.

실행 (기본값 = COCO 사전학습 가중치, 별도 학습 없이 바로 동작):
    ~/miniconda3/envs/JOB2/bin/python pipeline/step3_detect.py --limit-videos 3

직접 학습한 가중치를 쓸 때:
    ... step3_detect.py --config models/cascade_rcnn_fpn.py --checkpoint work_dirs/.../epoch_24.pth
"""
import argparse
import json
from pathlib import Path

import mmdet
import torch
from mmdet.apis import inference_detector, init_detector

ROOT = Path(__file__).resolve().parent.parent
MMDET_CFG = Path(mmdet.__file__).parent / ".mim/configs"

# COCO 80클래스 중 동물에 해당하는 인덱스. 사전학습 가중치를 그대로 쓸 때
# 이것들만 남기고 전부 "animal" 한 종류로 합친다 — 종 구분은 분류기 담당.
COCO_ANIMAL_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}   # bird~giraffe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path,
                    default=MMDET_CFG / "cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py")
    ap.add_argument("--checkpoint", default="https://download.openmmlab.com/mmdetection/v2.0/"
                    "cascade_rcnn/cascade_rcnn_r50_fpn_1x_coco/"
                    "cascade_rcnn_r50_fpn_1x_coco_20200316-3dc56deb.pth")
    ap.add_argument("--frames-root", default=ROOT / "DATA_IMAGE_FRAME", type=Path)
    ap.add_argument("--out", default=ROOT / "pipeline/work/detections.json", type=Path)
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--limit-videos", type=int, default=3, help="0이면 전체")
    ap.add_argument("--frame-stride", type=int, default=5, help="N프레임마다 1장만 처리")
    ap.add_argument("--coco-pretrained", action="store_true", default=None,
                    help="COCO 80클래스 가중치를 쓰는 경우(기본 자동 판정)")
    args = ap.parse_args()

    # 사용자가 직접 학습한 config 를 주면 클래스 필터를 끄고 전부 살린다
    is_coco = args.coco_pretrained
    if is_coco is None:
        is_coco = "/.mim/configs/" in str(args.config)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = init_detector(str(args.config), args.checkpoint, device=device)
    print(f"[step3] {args.config.name} | {device} | "
          f"{'COCO 사전학습(동물만 필터)' if is_coco else '커스텀 가중치'}")

    videos = sorted(d for d in args.frames_root.iterdir() if d.is_dir())
    if args.limit_videos:
        videos = videos[:args.limit_videos]

    images, annotations = [], []
    img_id = ann_id = 0
    for vd in videos:
        frames = sorted(vd.glob("*.jpg"))[::args.frame_stride]
        for f in frames:
            img_id += 1
            res = inference_detector(model, str(f))
            inst = res.pred_instances
            keep = inst.scores >= args.min_score
            bboxes = inst.bboxes[keep].cpu().numpy()
            scores = inst.scores[keep].cpu().numpy()
            labels = inst.labels[keep].cpu().numpy()

            h, w = res.ori_shape
            # frame_idx 는 파일명 끝 4자리(1-base) 에서 0-base 로 되돌린다
            frame_idx = int(f.stem.split("_")[-1]) - 1
            images.append({"id": img_id, "file_name": str(f.relative_to(args.frames_root)),
                           "width": int(w), "height": int(h),
                           "video": vd.name + ".MP4", "frame_idx": frame_idx})

            for box, sc, lb in zip(bboxes, scores, labels):
                if is_coco and int(lb) not in COCO_ANIMAL_IDS:
                    continue
                x1, y1, x2, y2 = box.tolist()
                ann_id += 1
                annotations.append({
                    "id": ann_id, "image_id": img_id, "category_id": 1,
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                    "area": round((x2 - x1) * (y2 - y1), 1),
                    "iscrowd": 0, "score": round(float(sc), 4),
                })
        print(f"[step3] {vd.name}: 프레임 {len(frames)}장 / 누적 검출 {len(annotations)}건")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "animal"}],
    }, ensure_ascii=False))
    print(f"\n[step3] 이미지 {len(images)}장 / 검출 {len(annotations)}건 -> {args.out}")


if __name__ == "__main__":
    main()
