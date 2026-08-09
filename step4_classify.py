"""STEP 4 — 탐지 결과 + 분류기 -> 최종 결과.

탐지기가 준 bbox 를 잘라 분류기에 넣고, 마지막에 영상 단위로 확률을 평균내
영상 하나에 종 하나를 정한다. 카메라트랩은 한 영상에 보통 한 종만 나오므로
프레임별 답을 그대로 쓰는 것보다 영상 단위 집계가 훨씬 안정적이다.

실행:
    python pipeline/step4_classify.py --coco pipeline/work/detections.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

from common import crop_box, resolve_frame_path

ROOT = Path(__file__).resolve().parent.parent


def load_classifier(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = timm.create_model(ck["model_name"], pretrained=False,
                              num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    return model, ck["classes"], ck["data_cfg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=ROOT / "pipeline/work/detections.json", type=Path,
                    help="STEP3 탐지 결과(또는 아무 COCO 형식 탐지 결과)")
    ap.add_argument("--ckpt", default=ROOT / "pipeline/work/classifier.pt", type=Path)
    ap.add_argument("--frames-root", default=ROOT / "DATA_IMAGE_FRAME", type=Path)
    ap.add_argument("--out", default=ROOT / "pipeline/work/results.json", type=Path)
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit-videos", type=int, default=0, help="0이면 전체")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, data_cfg = load_classifier(args.ckpt, device)
    size = data_cfg["input_size"][-1]
    mean = np.array(data_cfg["mean"], dtype=np.float32)
    std = np.array(data_cfg["std"], dtype=np.float32)
    print(f"[step4] 분류기 {len(classes)}클래스 {classes} | input {size} | {device}")

    coco = json.loads(args.coco.read_text())
    images = {im["id"]: im for im in coco["images"]}

    keep_videos = None
    if args.limit_videos:
        vids = sorted({im.get("video", "") for im in coco["images"]})
        keep_videos = set(vids[:args.limit_videos])

    # 프레임을 한 번만 읽도록 image_id 로 검출을 묶는다
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("score", 1.0) < args.min_score:
            continue
        im_rec = images.get(ann["image_id"])
        if im_rec is None:
            continue
        if keep_videos is not None and im_rec.get("video", "") not in keep_videos:
            continue
        by_image[ann["image_id"]].append(ann)

    detections, batch_px, batch_meta = [], [], []

    def flush():
        if not batch_px:
            return
        x = torch.from_numpy(np.stack(batch_px)).to(device)
        with torch.no_grad():
            prob = model(x).softmax(1).cpu().numpy()
        for meta, p in zip(batch_meta, prob):
            k = int(p.argmax())
            detections.append({**meta, "species": classes[k],
                               "species_conf": round(float(p[k]), 4),
                               "probs": [round(float(v), 4) for v in p]})
        batch_px.clear()
        batch_meta.clear()

    for image_id, anns in by_image.items():
        path = resolve_frame_path(images[image_id], args.frames_root)
        if path is None:
            continue
        im = cv2.imread(str(path))
        if im is None:
            continue
        for ann in anns:
            patch = crop_box(im, ann["bbox"], out=size)
            if patch is None:
                continue
            # BGR uint8 HWC -> RGB float CHW 정규화
            arr = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch_px.append(((arr - mean) / std).transpose(2, 0, 1))
            batch_meta.append({
                "video": images[image_id].get("video"),
                "frame_idx": images[image_id].get("frame_idx"),
                "bbox": [round(float(v), 1) for v in ann["bbox"]],
                "det_score": round(float(ann.get("score", 1.0)), 4),
            })
            if len(batch_px) >= args.bs:
                flush()
    flush()

    # ── 영상 단위 집계 ──────────────────────────────────────────
    #    탐지 점수를 가중치로 써서 확률을 평균낸다. 흐릿한 검출이
    #    확신에 찬 검출과 같은 표를 갖지 않도록.
    per_video = defaultdict(lambda: np.zeros(len(classes)))
    per_video_n = defaultdict(float)
    for d in detections:
        w = d["det_score"]
        per_video[d["video"]] += np.array(d["probs"]) * w
        per_video_n[d["video"]] += w

    videos = []
    for v, acc in per_video.items():
        p = acc / max(per_video_n[v], 1e-6)
        k = int(p.argmax())
        videos.append({"video": v, "species": classes[k],
                       "conf": round(float(p[k]), 4),
                       "n_detections": sum(1 for d in detections if d["video"] == v)})
    videos.sort(key=lambda x: x["video"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"classes": classes, "videos": videos, "detections": detections},
        ensure_ascii=False, indent=1))

    print(f"[step4] 검출 {len(detections)}건 분류 완료 / 영상 {len(videos)}개")
    for v in videos[:15]:
        print(f"         {v['video']:24s} -> {v['species']:16s} "
              f"conf {v['conf']:.3f} ({v['n_detections']}건)")
    if len(videos) > 15:
        print(f"         ... 외 {len(videos)-15}개")
    print(f"[step4] 저장: {args.out}")


if __name__ == "__main__":
    main()
