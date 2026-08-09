"""STEP 2 — 크롭 데이터셋으로 EfficientNet 분류기 파인튜닝 (timm).

모델은 --model 문자열 하나만 바꾸면 교체된다. 나머지 코드는 동일:
    efficientnet_b0.ra_in1k              (기본, 4M params — CPU 에서도 돌아감)
    tf_efficientnet_b3.ns_jft_in1k       (v1 계열 중 가장 강함)
    tf_efficientnetv2_s.in21k_ft_in1k    (v2, 384px 권장 — GPU 필요)

실행:
    python pipeline/step2_train_classifier.py --epochs 5
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

ROOT = Path(__file__).resolve().parent.parent


def build_loaders(crops: Path, data_cfg: dict, bs: int, workers: int):
    from timm.data import create_transform

    train_tf = create_transform(
        input_size=data_cfg["input_size"], is_training=True,
        mean=data_cfg["mean"], std=data_cfg["std"],
        auto_augment="rand-m9-mstd0.5", re_prob=0.25,   # RandomErasing = 부분 가림 대응
    )
    # 야간 IR 프레임은 흑백이라 색 단서가 없다. 학습 때 일부러 흑백을 섞어
    # 형태만으로도 판별하도록 만든다.
    from torchvision import transforms
    train_tf = transforms.Compose([transforms.RandomGrayscale(p=0.3), train_tf])

    val_tf = create_transform(
        input_size=data_cfg["input_size"], is_training=False,
        mean=data_cfg["mean"], std=data_cfg["std"], crop_pct=1.0,
    )

    train_ds = ImageFolder(crops / "train", transform=train_tf)
    val_ds = ImageFolder(crops / "val", transform=val_tf)

    # 클래스 불균형 대응: 역빈도 가중 샘플러로 희소 클래스를 자주 뽑는다.
    counts = Counter(train_ds.targets)
    weights = [1.0 / counts[t] for t in train_ds.targets]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_ld = DataLoader(train_ds, batch_size=bs, sampler=sampler,
                          num_workers=workers, pin_memory=True, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=workers)
    return train_ds, val_ds, train_ld, val_ld


@torch.no_grad()
def evaluate(model, loader, device, classes):
    model.eval()
    correct = total = 0
    per_cls = Counter()
    per_cls_n = Counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
        for t, p in zip(y.tolist(), pred.tolist()):
            per_cls_n[t] += 1
            per_cls[t] += int(t == p)
    # 클래스별 정확도의 평균(balanced accuracy). 전체 정확도만 보면
    # 다수 클래스에 쏠린 모델을 좋다고 착각하게 된다.
    bal = sum(per_cls[c] / per_cls_n[c] for c in per_cls_n) / max(len(per_cls_n), 1)
    detail = {classes[c]: round(per_cls[c] / per_cls_n[c], 3) for c in sorted(per_cls_n)}
    return correct / max(total, 1), bal, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default=ROOT / "pipeline/work/crops", type=Path)
    ap.add_argument("--out", default=ROOT / "pipeline/work/classifier.pt", type=Path)
    ap.add_argument("--model", default="efficientnet_b0.ra_in1k")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = len(list((args.crops / "train").iterdir()))

    model = timm.create_model(args.model, pretrained=True, num_classes=n_classes,
                              drop_rate=0.3, drop_path_rate=0.2)
    data_cfg = timm.data.resolve_model_data_config(model)
    model.to(device)

    train_ds, val_ds, train_ld, val_ld = build_loaders(
        args.crops, data_cfg, args.bs, args.workers)
    classes = train_ds.classes
    print(f"[step2] {args.model} | {n_classes}클래스 | input {data_cfg['input_size']} | {device}")
    print(f"[step2] train {len(train_ds)}장 / val {len(val_ds)}장 | 클래스 {classes}")

    # backbone 은 작은 lr, 새로 만든 head 는 큰 lr. 사전학습 특징이 초반
    # 큰 gradient 에 망가지는 걸 막는다.
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr * 0.1},
        {"params": list(head.parameters()), "lr": args.lr},
    ], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device, enabled=(device == "cuda"))

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = n = 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, enabled=(device == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * y.numel()
            n += y.numel()
        sched.step()

        acc, bal, detail = evaluate(model, val_ld, device, classes)
        print(f"[step2] epoch {ep}/{args.epochs}  loss {run_loss/max(n,1):.3f}  "
              f"val_acc {acc:.3f}  balanced_acc {bal:.3f}  {detail}")

        if bal > best:
            best = bal
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_name": args.model,
                "classes": classes,
                "data_cfg": {k: v for k, v in data_cfg.items() if k != "crop_mode"},
                "state_dict": model.state_dict(),
            }, args.out)
            print(f"         -> 저장 ({args.out.name}, balanced_acc {bal:.3f})")

    print(f"\n[step2] 완료. best balanced_acc {best:.3f} | {args.out}")
    (args.out.parent / "classes.json").write_text(json.dumps(classes, ensure_ascii=False))


if __name__ == "__main__":
    main()
