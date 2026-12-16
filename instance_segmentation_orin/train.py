import torch
from torch.utils.data import DataLoader
from model import InstanceSegmentation
from loss import DetectionLoss
from dataset import SegmentationDataset, collate_fn
from functools import partial
from pathlib import Path


def train(epochs=50, device="cpu", pretrained=None):
    torch.set_num_threads(1)
    num_classes = 2  # seg 라벨의 클래스 id가 0~1 (dataset_320/classes.txt.txt: cls0, cls1)
    img_size = 320
    EPOCH = epochs

    Path("./ckpt").mkdir(exist_ok=True)
    Path("./log").mkdir(exist_ok=True)

    dataset = SegmentationDataset(r"./dataset_320/images/train", img_size=img_size, augment=True)   # 가벼운 증강 켬
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        collate_fn=partial(collate_fn, img_size=img_size),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    model = InstanceSegmentation(num_classes=num_classes).to(device)
    if pretrained:
        missing, unexpected = model.load_backbone(pretrained, device)
        print(f"백본 불러옴: {pretrained} (missing {len(missing)}, unexpected {len(unexpected)})")
    criterion = DetectionLoss(num_classes=num_classes)

    # 사전학습된 CNN 백본(pretrained_cnn_gb10)은 lr을 작게(1e-4), 처음부터 학습하는 neck/head는 1e-3
    # (백본에 1e-3을 주면 학습 초반에 사전학습된 가중치가 망가지기 쉬움)
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-4},
            {"params": other_params, "lr": 1e-3},
        ],
        weight_decay=5e-4,
    )

    # warmup 3 epoch(lr의 1% -> 100%) 후 cosine
    warmup_epochs = 3
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
            ),
        ],
        milestones=[warmup_epochs],
    )

    start_epoch = 0
    ckpt_path = Path(r"./ckpt/checkpoint_last.pth")

    if ckpt_path.exists():
        print(f"체크포인트: {ckpt_path} - 이어서 학습합니다.")
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"epoch {start_epoch}부터 재개")
    else:
        print("체크포인트 없음 — 처음부터 학습합니다.")

    for epoch in range(start_epoch, EPOCH):
        model.train()
        running = {"cls": 0.0, "box": 0.0, "dfl": 0.0, "seg": 0.0}
        for images, gt_labels, gt_bboxes, mask_gt, gt_masks in loader:
            images = images.to(device, non_blocking=True).float().div_(255)
            gt_masks = gt_masks.to(device, non_blocking=True)
            gt_labels, gt_bboxes, mask_gt = (
                gt_labels.to(device, non_blocking=True),
                gt_bboxes.to(device, non_blocking=True),
                mask_gt.to(device, non_blocking=True),
            )

            # 모델 계산(backbone/neck/head)만 bf16 -> 빠르고 메모리 적게 씀
            # bf16은 지수 범위가 fp32와 같아서 overflow가 없음 -> GradScaler 불필요
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
                c3, c4, c5 = model.backbone(images)
                p3, p4, p5 = model.neck(c3, c4, c5)
                feats = [p3, p4, p5]
                x, mc, proto = model.head(feats)

            # loss는 fp32로 계산 (박스 IoU, DFL, 라벨 할당(TAL)은 정밀도가 중요)
            preds = ([xi.float() for xi in x], mc.float(), proto.float())
            loss_cls, loss_box, loss_dfl, loss_seg = criterion(
                preds, gt_labels, gt_bboxes, mask_gt, gt_masks
            )
            loss = 0.5 * loss_cls + 7.5 * loss_box + 1.5 * loss_dfl + 7.5 * loss_seg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running["cls"] += loss_cls.item()
            running["box"] += loss_box.item()
            running["dfl"] += loss_dfl.item()
            running["seg"] += loss_seg.item()

        scheduler.step()
        n = len(loader)
        avg_cls = running["cls"] / n
        avg_box = running["box"] / n
        avg_dfl = running["dfl"] / n
        avg_seg = running["seg"] / n
        backbone_lr, current_lr = scheduler.get_last_lr()  # [백본, neck/head]

        print(
            f"epoch {epoch:3d} | lr {current_lr:.5f} (backbone {backbone_lr:.6f}) | "
            f"cls {avg_cls:.3f} box {avg_box:.3f} dfl {avg_dfl:.3f} seg {avg_seg:.3f}"
        )

        with open("./log/log.txt", "a", encoding="UTF-8") as f:
            f.write(
                f"Epoch {epoch}: cls={avg_cls:.4f}, box={avg_box:.4f}, "
                f"dfl={avg_dfl:.4f}, seg={avg_seg:.4f}, lr={current_lr:.6f}, backbone_lr={backbone_lr:.6f}\n"
            )

        # 학습 재개용: 지금처럼 전부 저장
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            },
            "./ckpt/checkpoint_last.pth",
        )

        # 추론·배포용: 가중치만
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
            },
            "./ckpt/best_weights.pth",
        )


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.xpu.is_available():  # Intel Arc 등 Intel GPU
        device = "xpu"
    else:
        device = "cpu"
    print("device:", device)

    train(
        epochs=120,
        device=device,
        pretrained=rf"./state_dict/pretrained_cnn_19.pth",
    )
