"""STEP 1 — 탐지 결과(COCO json) + 프레임 이미지 -> 분류기 학습용 크롭 데이터셋.

출력 구조 (torchvision ImageFolder 가 그대로 읽는 형태):
    work/crops/train/<class>/*.jpg
    work/crops/val/<class>/*.jpg

실행:
    python pipeline/step1_make_crops.py
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2

from common import crop_box, resolve_frame_path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=ROOT / "camtrap_pro/report_full_run2/detections_run2_coco.json",
                    type=Path, help="탐지 결과 COCO json")
    ap.add_argument("--frames-root", default=ROOT / "DATA_IMAGE_FRAME", type=Path)
    ap.add_argument("--out", default=ROOT / "pipeline/work/crops", type=Path)
    ap.add_argument("--min-score", type=float, default=0.5, help="이 점수 미만 검출은 버림")
    ap.add_argument("--min-side", type=int, default=32, help="너무 작은 박스는 학습에 노이즈")
    ap.add_argument("--cap", type=int, default=600, help="클래스당 train 최대 크롭 수(불균형 완화)")
    ap.add_argument("--val-cap", type=int, default=150, help="클래스당 val 최대 크롭 수")
    ap.add_argument("--min-count", type=int, default=20, help="이보다 적은 클래스는 제외")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    coco = json.loads(args.coco.read_text())
    images = {im["id"]: im for im in coco["images"]}
    catname = {c["id"]: c["name"] for c in coco["categories"]}

    # ── 1) 로컬에 프레임이 실제로 있는 검출만 남긴다 ────────────────
    #    (run2 json 은 1941개 영상 기준인데 로컬 프레임은 일부만 있음)
    per_class = defaultdict(list)   # class -> [(video, image_id, bbox)]
    for ann in coco["annotations"]:
        if ann.get("score", 1.0) < args.min_score:
            continue
        _, _, w, h = ann["bbox"]
        if min(w, h) < args.min_side:
            continue
        im_rec = images.get(ann["image_id"])
        if im_rec is None or resolve_frame_path(im_rec, args.frames_root) is None:
            continue
        per_class[catname[ann["category_id"]]].append(
            (Path(im_rec.get("video", "unknown")).stem, ann["image_id"], ann["bbox"])
        )

    per_class = {k: v for k, v in per_class.items() if len(v) >= args.min_count}
    if not per_class:
        raise SystemExit("사용할 수 있는 크롭이 없습니다. --min-score/--min-count 를 낮춰보세요.")

    print(f"[step1] 사용 클래스 {len(per_class)}개")
    for k, v in sorted(per_class.items(), key=lambda x: -len(x[1])):
        print(f"         {k:16s} {len(v):6d}개 검출 / {len({t[0] for t in v})}개 영상")

    # ── 2) train/val 분할: 반드시 "영상 단위" ──────────────────────
    #    같은 영상의 연속 프레임이 train 과 val 에 나뉘면 거의 같은 사진을
    #    양쪽에서 보게 되어 val 정확도가 허수가 된다(데이터 누수).
    split = {}   # class -> {"train": [...], "val": [...]}
    for cls, items in per_class.items():
        videos = sorted({t[0] for t in items})
        rng.shuffle(videos)
        n_val = max(1, int(len(videos) * args.val_ratio)) if len(videos) >= 3 else 0
        val_videos = set(videos[:n_val])

        if n_val == 0:
            # 영상이 1~2개뿐인 희소 클래스는 어쩔 수 없이 검출 단위로 나눈다
            shuffled = items[:]
            rng.shuffle(shuffled)
            k = max(1, int(len(shuffled) * args.val_ratio))
            split[cls] = {"val": shuffled[:k], "train": shuffled[k:]}
            print(f"[step1] {cls}: 영상이 {len(videos)}개뿐이라 검출 단위로 분할(누수 주의)")
        else:
            tr = [t for t in items if t[0] not in val_videos]
            va = [t for t in items if t[0] in val_videos]
            split[cls] = {"train": tr, "val": va}

        # 클래스당 상한 적용. duck 이 전체의 88% 라 상한이 없으면 분류기가
        # "무조건 duck" 만 답해도 정확도가 높게 나와버린다.
        for subset, cap in (("train", args.cap), ("val", args.val_cap)):
            rng.shuffle(split[cls][subset])
            split[cls][subset] = split[cls][subset][:cap]

    # ── 3) 크롭 저장 ──────────────────────────────────────────────
    #    같은 프레임을 여러 번 읽지 않도록 image_id 로 묶어서 처리
    todo = defaultdict(list)   # image_id -> [(subset, cls, bbox, seq)]
    seq = 0
    for cls, parts in split.items():
        for subset in ("train", "val"):
            for video, image_id, bbox in parts[subset]:
                todo[image_id].append((subset, cls, bbox, seq))
                seq += 1

    saved = defaultdict(int)
    for image_id, jobs in todo.items():
        im = cv2.imread(str(resolve_frame_path(images[image_id], args.frames_root)))
        if im is None:
            continue
        for subset, cls, bbox, s in jobs:
            patch = crop_box(im, bbox, out=args.img_size)
            if patch is None:
                continue
            d = args.out / subset / cls
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{image_id}_{s}.jpg"), patch)
            saved[(subset, cls)] += 1

    print(f"\n[step1] 저장 위치: {args.out}")
    for subset in ("train", "val"):
        total = sum(v for (s, _), v in saved.items() if s == subset)
        detail = ", ".join(f"{c}:{v}" for (s, c), v in sorted(saved.items()) if s == subset)
        print(f"         {subset:5s} {total:5d}장  ({detail})")


if __name__ == "__main__":
    main()
