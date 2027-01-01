"""Đánh giá cplir_256_fp32.tflite + YOLOv8n trên ảnh thời tiết THẬT, cùng quy trình 256×256 như app.

data/weatherbench_test/<haze|rain|snow>/<input|target>/N.jpg : có ảnh sạch, tính PSNR. Kết quả YOLO trên ảnh sạch
    được dùng làm chuẩn (không phải nhãn do người gán) để đếm vật thể tìm lại được và vật thể báo sai.
data/wikimedia/*.jpg : không có ảnh sạch, chỉ so sánh kết quả YOLO trước/sau.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_samples import CONF, CPLIR_SIZE, IOU, YOLO_SIZE, Tflite, psnr


def load(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def shrink(image, interpolation=cv2.INTER_AREA):
    return cv2.resize(image, (CPLIR_SIZE, CPLIR_SIZE), interpolation=interpolation)


def detect(yolo, image):
    """Trả về [(lớp, điểm, x1, y1, x2, y2)], toạ độ trong khung 640 đã letterbox."""
    h, w = image.shape[:2]
    scale = YOLO_SIZE / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114 / 255, np.float32)
    x0, y0 = (YOLO_SIZE - nw) // 2, (YOLO_SIZE - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(image, (nw, nh))
    (output, *_), _ = yolo(canvas)
    if output.shape[0] < output.shape[1]:
        output = output.T
    classes, best = output[:, 4:84].argmax(1), output[:, 4:84].max(1)
    keep = best > CONF
    boxes, classes, best = output[keep, :4].copy(), classes[keep], best[keep]
    boxes[:, :2] -= boxes[:, 2:] / 2
    result = []
    for c in np.unique(classes):
        index = np.where(classes == c)[0]
        for k in np.array(cv2.dnn.NMSBoxes(boxes[index].tolist(), best[index].tolist(), CONF, IOU)).flatten():
            x, y, bw, bh = boxes[index[k]]
            result.append((int(c), float(best[index[k]]), float(x), float(y), float(x + bw), float(y + bh)))
    return sorted(result, key=lambda r: -r[1])


def iou(a, b):
    w = min(a[4], b[4]) - max(a[2], b[2])
    h = min(a[5], b[5]) - max(a[3], b[3])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[4] - r[2]) * (r[5] - r[3])
    return w * h / (area(a) + area(b) - w * h)


def matched(found, reference):
    """Số vật thể trong found khớp một-một với reference (cùng lớp, IoU >= 0,5)."""
    left, count = list(reference), 0
    for d in found:
        best = max((r for r in left if r[0] == d[0]), key=lambda r: iou(d, r), default=None)
        if best is not None and iou(d, best) >= 0.5:
            left.remove(best)
            count += 1
    return count


def weatherbench(root, cplir, yolo, limit):
    rows = []
    for kind in ("haze", "rain", "snow"):
        files = sorted((root / kind / "input").glob("*.jpg"), key=lambda p: int(p.stem))[:limit]
        for n, path in enumerate(files, 1):
            bad, clean = shrink(load(path)), shrink(load(root / kind / "target" / path.name))
            (restored, *_), ms = cplir(bad)
            restored = np.clip(restored, 0, 1)
            ref, before, after = (detect(yolo, im) for im in (clean, bad, restored))
            rows.append(dict(
                kind=kind, file=path.name, ms=round(ms),
                psnr_before=round(psnr(bad, clean), 3), psnr_after=round(psnr(restored, clean), 3),
                ref=len(ref), before=len(before), after=len(after),
                hit_before=matched(before, ref), hit_after=matched(after, ref)))
            if n % 50 == 0:
                print(kind, n, flush=True)
    return rows


def summarize(rows):
    summary = {}
    for kind in ("haze", "rain", "snow", "all"):
        part = [r for r in rows if kind in (r["kind"], "all")]
        if not part:
            continue
        total = lambda key: sum(r[key] for r in part)
        mean = lambda key: round(total(key) / len(part), 2)
        summary[kind] = dict(
            images=len(part), psnr_before=mean("psnr_before"), psnr_after=mean("psnr_after"),
            improved=sum(r["psnr_after"] > r["psnr_before"] for r in part),
            images_with_objects=sum(r["ref"] > 0 for r in part), ref_objects=total("ref"),
            found_before=total("hit_before"), found_after=total("hit_after"),
            extra_before=total("before") - total("hit_before"), extra_after=total("after") - total("hit_after"),
            ms_median=int(np.median([r["ms"] for r in part])))
    return summary


def street(root, out, cplir, yolo, names):
    report = {}
    for path in sorted(root.glob("*.jpg")):
        image = load(path)
        h, w = image.shape[:2]
        ratio = 960 / max(h, w)
        back = lambda im: cv2.resize(im, (round(w * ratio), round(h * ratio)))
        x = shrink(image)
        (restored, *_), _ = cplir(x)
        restored = np.clip(restored, 0, 1)
        describe = lambda im: [f"{names[d[0]]} {d[1]:.2f}" for d in detect(yolo, im)]
        report[path.stem] = dict(original=describe(image), before=describe(back(x)), after=describe(back(restored)),
                                 change_db=round(psnr(x, restored), 1))
        pair = np.hstack([back(x), back(restored)])
        cv2.imwrite(str(out / f"{path.stem}_before_after.jpg"),
                    cv2.cvtColor((pair * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("output"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("real_results"))
    parser.add_argument("--limit", type=int, default=None, help="số ảnh mỗi loại, mặc định chạy hết")
    parser.add_argument("--only", choices=["weatherbench", "street"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cplir, yolo = Tflite(args.models / "cplir_256_fp32.tflite"), Tflite(args.models / "yolov8n_fp32.tflite")

    if args.only != "weatherbench":
        from ultralytics import YOLO
        names = YOLO("yolo/yolov8n.pt").names
        report = street(args.data / "wikimedia", args.out, cplir, yolo, names)
        (args.out / "street.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=1))
    if args.only != "street":
        rows = weatherbench(args.data / "weatherbench_test", cplir, yolo, args.limit)
        summary = summarize(rows)
        (args.out / "weatherbench.json").write_text(
            json.dumps(dict(summary=summary, rows=rows), indent=1), encoding="utf-8")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
