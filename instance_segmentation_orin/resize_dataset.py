"""dataset(848x480) -> dataset_320 (320x320, 늘이기 방식) 변환.

원본 폴더는 건드리지 않고 새 폴더에 결과를 씁니다.

- images/**/*.jpg  : 기본은 안티앨리어싱 없는 bilinear 리사이즈(--resample bilinear).
                     ONNX 안의 F.interpolate(mode="bilinear", align_corners=False)나
                     cv2.resize(INTER_LINEAR)와 같은 방식이라 추론 전처리와 맞는다.
                     --resample lanczos 는 안티앨리어싱 축소. JPEG 품질 95
- images/**/*.json : LabelMe/X-AnyLabeling 픽셀 좌표를 sx, sy 배율로 바꾸고 imageWidth/Height 갱신
- labels/**/*.txt  : YOLO 분할 라벨(0~1 정규화 좌표)은 늘이기 방식에서 값이 변하지 않으므로
                     형식/범위를 검사한 뒤 그대로 복사
- depth/*.png      : 최근접(nearest) 리사이즈, 16비트 깊이 값 보존(보간 없음)
- camera_info.json : fx, fy, ppx, ppy, width, height 갱신

사용법:
    python resize_dataset.py                       # dataset -> dataset_320
    python resize_dataset.py --src dataset --dst dataset_320 --size 320 --overwrite
    python resize_dataset.py --resample lanczos --overwrite   # 안티앨리어싱 버전
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def nearest_resize(arr, out_w, out_h):
    """픽셀 중심 정렬 최근접 리사이즈. 원본에 없는 값을 만들지 않는다."""
    h, w = arr.shape[:2]
    ys = np.minimum(((np.arange(out_h) + 0.5) * h / out_h).astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(out_w) + 0.5) * w / out_w).astype(np.int64), w - 1)
    return arr[ys[:, None], xs[None, :]]


def bilinear_resize(arr, out_w, out_h):
    """F.interpolate(mode="bilinear", align_corners=False, antialias=False)와 같은 계산.

    출력 픽셀마다 원본의 가까운 2x2 픽셀만 섞는다(안티앨리어싱 없음).
    """
    h, w = arr.shape[:2]

    def src_index(n_out, n_in):
        src = np.maximum((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0.0)
        i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, src - i0

    y0, y1, ty = src_index(out_h, h)
    x0, x1, tx = src_index(out_w, w)
    a = arr.astype(np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
    ty = ty[:, None, None]
    tx = tx[None, :, None]
    top = a[y0][:, x0] * (1 - tx) + a[y0][:, x1] * tx
    bot = a[y1][:, x0] * (1 - tx) + a[y1][:, x1] * tx
    out = top * (1 - ty) + bot * ty
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out[:, :, 0] if arr.ndim == 2 else out


def resize_image(src, dst, size, resample="bilinear"):
    img = Image.open(src)
    w, h = img.size
    if resample == "bilinear":
        out = Image.fromarray(bilinear_resize(np.array(img.convert("RGB")), size, size))
    else:
        out = img.resize((size, size), Image.Resampling.LANCZOS)
    if dst.suffix.lower() in {".jpg", ".jpeg"}:
        out.convert("RGB").save(dst, quality=95, subsampling=0)
    else:
        out.save(dst)
    return w, h


def resize_labelme_json(src, dst, size, img_wh=None):
    data = json.loads(src.read_text(encoding="utf-8"))
    w = img_wh[0] if img_wh else data["imageWidth"]
    h = img_wh[1] if img_wh else data["imageHeight"]
    sx, sy = size / w, size / h
    for shape in data.get("shapes", []):
        if shape.get("shape_type", "polygon") == "circle":
            print(f"  [경고] {src.name}: circle 도형은 비율이 바뀌면 원이 아니게 됩니다")
        shape["points"] = [[round(x * sx, 4), round(y * sy, 4)] for x, y in shape["points"]]
    data["imageWidth"] = size
    data["imageHeight"] = size
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def check_and_copy_label(src, dst):
    """YOLO 분할 라벨 검사: 'cls x1 y1 x2 y2 ...' 형식, 좌표 0~1."""
    problems = []
    for i, line in enumerate(src.read_text().splitlines(), 1):
        vals = line.split()
        if not vals:
            continue
        coords = list(map(float, vals[1:]))
        if len(coords) < 6 or len(coords) % 2:
            problems.append(f"{i}행: 좌표 개수 {len(coords)}")
        if coords and (min(coords) < 0 or max(coords) > 1):
            problems.append(f"{i}행: 0~1 범위를 벗어난 좌표")
    for p in problems:
        print(f"  [경고] {src.name} {p}")
    shutil.copy2(src, dst)


def resize_depth(src, dst, size):
    img = Image.open(src)
    arr = np.array(img)
    if arr.dtype not in (np.uint8, np.uint16):
        if arr.min() < 0 or arr.max() > 65535:
            raise ValueError(f"{src}: 16비트 범위를 벗어난 깊이 값")
        arr = arr.astype(np.uint16)
    out = nearest_resize(arr, size, size)
    Image.fromarray(out).save(dst)
    return img.size


def resize_camera_info(src, dst, size):
    info = json.loads(src.read_text(encoding="utf-8"))
    w, h = info["width"], info["height"]
    sx, sy = size / w, size / h
    info["fx"] = info["fx"] * sx
    info["fy"] = info["fy"] * sy
    # 픽셀 중심 기준 리사이즈와 같은 정렬: c' = (c + 0.5) * s - 0.5
    info["ppx"] = (info["ppx"] + 0.5) * sx - 0.5
    info["ppy"] = (info["ppy"] + 0.5) * sy - 0.5
    info["width"] = size
    info["height"] = size
    info["resized_from"] = [w, h]
    info["resize_mode"] = "stretch"
    dst.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=here / "dataset")
    ap.add_argument("--dst", type=Path, default=None)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--resample", choices=["bilinear", "lanczos"], default="bilinear",
                    help="bilinear: 안티앨리어싱 없음(추론의 F.interpolate와 동일), lanczos: 안티앨리어싱")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    src = args.src.resolve()
    dst = (args.dst or src.parent / f"{src.name}_{args.size}").resolve()
    if dst == src:
        raise SystemExit("출력 폴더가 원본과 같습니다")
    if dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{dst} 가 이미 있습니다. 덮어쓰려면 --overwrite")
        shutil.rmtree(dst)

    counts = {"images": 0, "json": 0, "labels": 0, "depth": 0}
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        top = rel.parts[0]
        ext = path.suffix.lower()

        if top == "images" and ext in IMG_EXTS:
            resize_image(path, out, args.size, args.resample)
            counts["images"] += 1
        elif top == "images" and ext == ".json":
            img = next((path.with_suffix(e) for e in IMG_EXTS if path.with_suffix(e).exists()), None)
            wh = Image.open(img).size if img else None
            resize_labelme_json(path, out, args.size, wh)
            counts["json"] += 1
        elif top == "labels" and ext == ".txt":
            check_and_copy_label(path, out)
            counts["labels"] += 1
        elif top == "depth" and ext in IMG_EXTS:
            resize_depth(path, out, args.size)
            counts["depth"] += 1
        elif rel.as_posix() == "camera_info.json":
            resize_camera_info(path, out, args.size)
        else:
            shutil.copy2(path, out)

    print(f"완료: {src} -> {dst} (resample={args.resample})")
    print("  " + ", ".join(f"{k} {v}개" for k, v in counts.items()))


if __name__ == "__main__":
    main()
