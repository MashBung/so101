import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2.functional as TF
from torchvision.io import decode_image, write_jpeg, ImageReadMode
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from model import InstanceSegmentation
from utils import crop_mask


@torch.no_grad()
def segment(
    model,
    image_path,
    img_size=320,
    conf_thres=0.6,
    iou_thres=0.45,
    mask_thres=0.5,
    device="cpu",
):
    model.eval()
    nc = model.head.num_classes

    # --- 이미지 전처리 (학습 때와 동일하게) ---
    orig = decode_image(image_path, mode=ImageReadMode.RGB)  # (3, H, W) uint8
    orig_h, orig_w = orig.shape[1:]
    img = TF.resize(orig, [img_size, img_size], antialias=False)
    x = img.unsqueeze(0).to(device).float().div_(255)  # (1, 3, H, W)

    # --- forward: eval 모드라 (박스 + 클래스 점수 + 마스크 계수), proto가 나옴 ---
    preds, proto = model(x)  # (1, 4+nc+32, A), (1, 32, 80, 80)
    preds = preds[0].transpose(0, 1)  # (A, 4+nc+32)

    boxes = preds[:, :4]  # xyxy 픽셀 (320 기준)
    scores = preds[:, 4 : 4 + nc]  # (A, nc) 클래스별 점수
    mc = preds[:, 4 + nc :]  # (A, 32) 마스크 계수

    # --- 각 위치의 최고 클래스와 점수 ---
    conf, cls = scores.max(dim=1)  # (A,), (A,)

    # --- 1. conf threshold로 거르기 ---
    keep = conf > conf_thres
    boxes, conf, cls, mc = boxes[keep], conf[keep], cls[keep], mc[keep]

    # --- 2. 클래스별 NMS ---
    keep_idx = torchvision.ops.batched_nms(boxes, conf, cls, iou_thres)
    boxes, conf, cls, mc = boxes[keep_idx], conf[keep_idx], cls[keep_idx], mc[keep_idx]

    if len(boxes) == 0:
        return (
            orig,
            boxes.cpu(),
            conf.cpu(),
            cls.cpu(),
            torch.zeros(0, orig_h, orig_w, dtype=torch.bool),
        )

    # --- 3. 원본 이미지 크기로 좌표 복원 ---
    scale_x, scale_y = orig_w / img_size, orig_h / img_size
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    # --- 4. 마스크 조립: 계수 @ proto -> 원본 크기로 확대 -> 박스 밖 0 -> threshold ---
    nm, mh, mw = proto.shape[1:]
    masks = (mc @ proto[0].view(nm, -1)).view(-1, mh, mw)  # (N, 80, 80) 로짓
    masks = F.interpolate(
        masks[None], size=(orig_h, orig_w), mode="bilinear", align_corners=False
    )[0]
    masks = crop_mask(masks.sigmoid(), boxes) > mask_thres  # (N, H, W) bool

    return (
        orig,
        boxes.cpu(),
        conf.cpu(),
        cls.cpu(),
        masks.cpu(),
    )  # (3,H,W), (N,4), (N,), (N,), (N,H,W)


def draw(orig, boxes, conf, cls, masks, save_path="result_seg_01pth.jpg"):
    if len(boxes):
        orig = draw_segmentation_masks(orig, masks, alpha=0.5, colors="lime")
        labels = [f"cls{k} {c:.2f}" for k, c in zip(cls.tolist(), conf.tolist())]
        orig = draw_bounding_boxes(orig, boxes, labels=labels, colors="red", width=3)
    write_jpeg(orig, save_path)
    print("저장:", save_path)


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.xpu.is_available():
        device = "xpu"
    else:
        device = "cpu"
    nc = 2

    model = InstanceSegmentation(num_classes=nc).to(device)
    ckpt = torch.load("./ckpt/best_weights.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    image_path = r"./0061.jpg"  # 실제 파일명으로
    orig, boxes, conf, cls, masks = segment(model, image_path, device=device)

    print(f"검출 {len(boxes)}개")
    for box, c, k, m in zip(boxes.tolist(), conf.tolist(), cls.tolist(), masks):
        print(
            f"  cls{k} conf {c:.3f} box {[round(v, 1) for v in box]} mask {int(m.sum())}px"
        )

    draw(orig, boxes, conf, cls, masks)
