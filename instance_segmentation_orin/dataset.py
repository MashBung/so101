import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import torchvision.transforms.v2 as tf
from PIL import Image, ImageDraw
import numpy as np

class SegmentationDataset(Dataset):
    def __init__(self, img_dir, img_size=320, augment=False):
        self.img_dir = Path(img_dir)
        self.img_size = img_size
        self.mask_size = img_size // 4
        self.augment = augment   # True 면 학습용 가벼운 증강 (색 조금 + 좌우 뒤집기)

        # exts = {".png"}
        exts = {".jpg"}
        self.img_paths = sorted(
            p for p in self.img_dir.iterdir() if p.suffix.lower() in exts
        )

        self.transform = tf.Compose(
            [
                tf.ToImage(),
                # tf.ToDtype(torch.float32, scale=True),
            ]
        )
        # 가벼운 증강 : 색만 살짝 (조명 변화에 강하게). 위치·모양은 안 바뀌어서 라벨은 그대로
        self.color_aug = tf.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
        self.flip_p = 0.5        # 좌우 뒤집기 확률 (뒤집으면 polygon x 좌표도 1 - x 로 같이 뒤집음)

    def __len__(self):
        return len(self.img_paths)

    def label_path(self, img_path):
        parts = list(img_path.parts)
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]

        # --- 이미지 ---
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)  # (3, H, W), 0~1

        flip = False
        if self.augment:
            img = self.color_aug(img)                       # uint8 그대로 색만 바꿈
            flip = torch.rand(1).item() < self.flip_p
            if flip:
                img = torch.flip(img, dims=[2])             # 좌우 뒤집기 (W 축)

        # --- 라벨 ---
        label_path = self.label_path(img_path)
        boxes, masks = [], []
        if label_path.exists():
            with open(label_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    values = list(map(float, line.split()))
                    cls = values[0]
                    poly = torch.tensor(values[1:]).view(-1, 2)
                    if flip:
                        poly[:, 0] = 1.0 - poly[:, 0]               # 이미지를 뒤집었으면 polygon 도 같이

                    x1, y1 = poly.min(0).values
                    x2, y2 = poly.max(0).values
                    boxes.append([cls, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])
                    m = Image.new("L", (self.mask_size, self.mask_size), 0)
                    ImageDraw.Draw(m).polygon((poly * self.mask_size).flatten().tolist(), fill=1)
                    masks.append(torch.from_numpy(np.array(m)))
        labels = (
            torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 5)
        )
        masks = torch.stack(masks).float() if masks else torch.zeros(0, self.mask_size, self.mask_size)

        return img, labels, masks


def collate_fn(batch, img_size=320):
    images, labels_list, masks_list = zip(*batch)  # batch: [(img, labels), ...]

    # --- 1. 이미지 스택 ---
    images = torch.stack(images, dim=0)  # (B, 3, H, W)

    b = len(labels_list)
    max_gt = max(len(label) for label in labels_list)
    max_gt = max(max_gt, 1)

    # --- 2. 패딩 컨테이너 ---
    gt_labels = torch.zeros(b, max_gt, 1)
    gt_bboxes = torch.zeros(b, max_gt, 4)
    mask_gt = torch.zeros(b, max_gt, 1)
    mask_size = img_size // 4
    gt_masks = torch.zeros(b, max_gt, mask_size, mask_size)

    for i, labels in enumerate(labels_list):
        n = len(labels)
        if n == 0:
            continue

        cls = labels[:, 0:1]
        cx, cy, w, h = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]

        # --- 3. 정규화 xywh -> 픽셀 xyxy ---
        x1 = (cx - w / 2) * img_size
        y1 = (cy - h / 2) * img_size
        x2 = (cx + w / 2) * img_size
        y2 = (cy + h / 2) * img_size
        boxes = torch.stack([x1, y1, x2, y2], dim=1)  # (n, 4)

        gt_labels[i, :n] = cls
        gt_bboxes[i, :n] = boxes
        mask_gt[i, :n] = 1.0
        gt_masks[i, :n] = masks_list[i]

    return images, gt_labels, gt_bboxes, mask_gt, gt_masks


if __name__ == "__main__":
    dataset = SegmentationDataset(r"./data/images/train", img_size=320)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, img_size=320),
    )

    images, gt_labels, gt_bboxes, mask_gt, gt_masks = next(iter(loader))

    print("images   :", images.shape)  # (4, 3, 320, 320)
    print("gt_labels:", gt_labels.shape)  # (4, max_gt, 1)
    print("gt_bboxes:", gt_bboxes.shape)  # (4, max_gt, 4)
    print("mask_gt  :", mask_gt.shape)

    # 첫 이미지의 진짜 GT만 출력
    n = int(mask_gt[0].sum())
    print(f"\n이미지0 객체 수: {n}")
    print("박스(픽셀 xyxy):\n", gt_bboxes[0, :n])
    print("클래스:", gt_labels[0, :n].squeeze(-1).tolist())

    valid = gt_bboxes[mask_gt.squeeze(-1).bool()]
    print("\nx1<x2:", bool((valid[:, 0] < valid[:, 2]).all()))
    print("y1<y2:", bool((valid[:, 1] < valid[:, 3]).all()))
    print("범위 0~320:", bool((valid >= 0).all() and (valid <= 320).all()))

    print("gt_masks :", gt_masks.shape)   # (B, max_gt, 80, 80)
