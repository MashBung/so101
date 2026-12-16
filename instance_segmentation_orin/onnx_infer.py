import onnxruntime as ort
import cv2
import numpy as np

IMG_SIZE = 320  # ONNX 안에서 320x320으로 줄임 -> output의 박스 좌표도 320 기준


def nms(boxes, scores, iou_thres):
    # torchvision.ops.nms와 같은 방식: 점수 높은 순서로 고르고, 겹침(IoU)이 iou_thres보다 큰 박스는 버림
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]  # 점수 내림차순

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


def batched_nms(boxes, scores, cls, iou_thres):
    # torchvision.ops.batched_nms와 같은 방식: 클래스마다 박스를 멀리 떨어뜨려 놓고 한 번에 NMS
    # -> 다른 클래스끼리는 절대 겹치지 않으므로 클래스별 NMS와 같아짐
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    offsets = cls.astype(np.float32)[:, None] * (boxes.max() + 1)
    return nms(boxes + offsets, scores, iou_thres)


def crop_mask(masks, boxes):
    # utils.crop_mask와 같음: 박스 밖은 0
    n, h, w = masks.shape
    x1, y1, x2, y2 = np.split(boxes[:, :, None], 4, axis=1)  # 각각 (N,1,1)
    r = np.arange(w)[None, None, :]  # (1,1,W) 열 번호
    c = np.arange(h)[None, :, None]  # (1,H,1) 행 번호
    return masks * ((r >= x1) & (r < x2) & (c >= y1) & (c < y2))


def postprocess(output, proto, orig_h, orig_w, nc=2, conf_thres=0.6, iou_thres=0.45, mask_thres=0.5):
    # py_infer.py의 segment()에서 model(x) 이후와 같은 과정을 numpy로
    preds = output[0].T  # (A, 4+nc+32)
    proto = proto[0]  # (32, 80, 80)

    boxes = preds[:, :4]  # xyxy 픽셀 (320 기준)
    scores = preds[:, 4 : 4 + nc]  # (A, nc) 클래스별 점수
    mc = preds[:, 4 + nc :]  # (A, 32) 마스크 계수

    # --- 각 위치의 최고 클래스와 점수 ---
    conf = scores.max(axis=1)  # (A,)
    cls = scores.argmax(axis=1)  # (A,)

    # --- 1. conf threshold로 거르기 ---
    keep = conf > conf_thres
    boxes, conf, cls, mc = boxes[keep], conf[keep], cls[keep], mc[keep]

    # --- 2. 클래스별 NMS ---
    keep_idx = batched_nms(boxes, conf, cls, iou_thres)
    boxes, conf, cls, mc = boxes[keep_idx], conf[keep_idx], cls[keep_idx], mc[keep_idx]

    if len(boxes) == 0:
        return boxes, conf, cls, np.zeros((0, orig_h, orig_w), dtype=bool)

    # --- 3. 원본 이미지 크기로 좌표 복원 (320x320으로 늘려서 학습 -> 가로, 세로 따로) ---
    boxes = boxes.copy()
    scale_x, scale_y = orig_w / IMG_SIZE, orig_h / IMG_SIZE
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    # --- 4. 마스크 조립: 계수 @ proto -> 원본 크기로 확대 -> 박스 밖 0 -> threshold ---
    nm, mh, mw = proto.shape
    masks = (mc @ proto.reshape(nm, -1)).reshape(-1, mh, mw)  # (N, 80, 80) 로짓
    # cv2 INTER_LINEAR = F.interpolate(bilinear, align_corners=False)와 같은 방식 (확대라 안티에일리어싱 무관)
    masks = np.stack([cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) for m in masks])
    masks = 1 / (1 + np.exp(-masks))  # sigmoid
    masks = crop_mask(masks, boxes) > mask_thres  # (N, H, W) bool

    return boxes, conf, cls, masks  # (N,4), (N,), (N,), (N,H,W)


def draw(img_bgr, boxes, conf, cls, masks, save_path="result_seg_onnx.jpg"):
    out = img_bgr.copy()
    if len(boxes):
        # 마스크: 초록색을 50% 섞기 (draw_segmentation_masks(alpha=0.5, colors="lime")와 같음)
        green = np.array([0, 255, 0], dtype=np.float32)  # BGR
        for m in masks:
            out[m] = (out[m] * 0.5 + green * 0.5).astype(np.uint8)
        # 박스 + 라벨 (빨간색, 두께 3)
        for (x1, y1, x2, y2), c, k in zip(boxes.astype(int).tolist(), conf.tolist(), cls.tolist()):
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(out, f"cls{k} {c:.2f}", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(save_path, out)
    print("저장:", save_path)


if __name__ == "__main__":
    onnx_path=r"./onnx/instance_segmentation.onnx"
    image_path=r"./0061.jpg"
    nc = 2

    model=ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    img=cv2.imread(image_path)  # (H, W, 3) uint8 BGR -> 전처리는 ONNX 안에서
    orig_h, orig_w = img.shape[:2]

    output, proto=model.run(None, {"image": img})  # (1, 4+nc+32, 2100), (1, 32, 80, 80)

    boxes, conf, cls, masks = postprocess(output, proto, orig_h, orig_w, nc=nc)

    print(f"검출 {len(boxes)}개")
    for box, c, k, m in zip(boxes.tolist(), conf.tolist(), cls.tolist(), masks):
        print(
            f"  cls{k} conf {c:.3f} box {[round(v, 1) for v in box]} mask {int(m.sum())}px"
        )

    draw(img, boxes, conf, cls, masks)
