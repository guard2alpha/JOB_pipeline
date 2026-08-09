"""파이프라인 공통 유틸 — 프레임 경로 해석 + 크롭."""
from pathlib import Path

import cv2
import numpy as np


def resolve_frame_path(img_rec: dict, frames_root: Path) -> Path | None:
    """COCO images 레코드 하나를 실제 로컬 jpg 경로로 바꾼다.

    두 가지 규칙을 순서대로 시도한다:
      1) file_name 을 frames_root 기준 상대경로로 그대로 사용
      2) video + frame_idx 조합  ->  <frames_root>/<video>/<video>_0001.jpg
         (run2 결과 json 의 file_name 은 'run2/xxx/f000_C.jpg' 라서 로컬에 없음.
          대신 video/frame_idx 는 살아있어서 이 규칙으로 복원한다. frame_idx 는
          0-base, 파일명 번호는 1-base 이므로 +1 한다.)
    """
    p = frames_root / img_rec["file_name"]
    if p.exists():
        return p

    video = img_rec.get("video")
    idx = img_rec.get("frame_idx")
    if video is None or idx is None:
        return None
    stem = Path(video).stem
    p = frames_root / stem / f"{stem}_{idx + 1:04d}.jpg"
    return p if p.exists() else None


def crop_box(im: np.ndarray, bbox, expand: float = 1.3, out: int = 224) -> np.ndarray | None:
    """bbox([x, y, w, h]) 를 정사각형으로 확장해 잘라내고 out x out 로 리사이즈.

    - 정사각형으로 맞추는 이유: 리사이즈 때 종횡비가 찌그러지지 않게.
    - expand 로 여백을 주는 이유: 주변 배경도 종 판별 단서가 되기 때문.
    - 이미지 밖으로 나간 부분은 0 으로 패딩한다. 단순히 clip 하면 대상이
      크롭 중앙에서 밀려나므로 패딩이 맞다.
    """
    H, W = im.shape[:2]
    x, y, w, h = bbox
    if w <= 1 or h <= 1:
        return None

    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * expand
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = int(round(cx + s / 2)), int(round(cy + s / 2))

    canvas = np.zeros((y1 - y0, x1 - x0, 3), dtype=im.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, W), min(y1, H)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]

    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_LINEAR)
