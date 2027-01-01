"""mAP của YOLOv8n trước/sau khi khôi phục bằng cplir_256_fp32.tflite, chia mảnh 256×256 như app.

Nhãn box vẽ tay nằm ở CplirApp/app/src/main/assets/eval/labels.json (30 ảnh test WeatherBench 512×512).
mAP theo cách của COCO: nội suy 101 điểm recall, tối đa 100 box mỗi ảnh, trung bình trên các lớp có nhãn.
Kết quả trên ảnh sạch cho biết mức cao nhất YOLOv8n đạt được với bộ nhãn này.

--psnr N: tính thêm PSNR khi chia mảnh trên N ảnh cách đều nhau của mỗi loại thời tiết.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import cv2
import numpy as np

from evaluate_samples import CPLIR_SIZE, YOLO_SIZE, Tflite, psnr

LABELS = Path("../CplirApp/app/src/main/assets/eval/labels.json")
DATA = Path("data/weatherbench_test")
KINDS = ("haze", "rain", "snow")
CONF, NMS_IOU, MAX_BOXES = 0.001, 0.7, 100
THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


def load(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def starts(length, overlap):
    if length <= CPLIR_SIZE:
        return [0]
    n = ceil((length - overlap) / (CPLIR_SIZE - overlap))
    return [(length - CPLIR_SIZE) * i // (n - 1) for i in range(n)]


def ramp(begin, index):
    weight = np.ones(CPLIR_SIZE)
    if index > 0 and (o := begin[index - 1] + CPLIR_SIZE - begin[index]) > 0:
        weight[:o] = (np.arange(o) + 0.5) / o
    if index < len(begin) - 1 and (o := begin[index] + CPLIR_SIZE - begin[index + 1]) > 0:
        weight[-o:] = np.minimum(weight[-o:], ((np.arange(o) + 0.5) / o)[::-1])
    return weight


def restore(cplir, image, overlap):
    h, w = image.shape[:2]
    ys, xs = starts(h, overlap), starts(w, overlap)
    total, weights = np.zeros((h, w, 3)), np.zeros((h, w, 1))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            (tile, *_), _ = cplir(image[y:y + CPLIR_SIZE, x:x + CPLIR_SIZE])
            m = (ramp(ys, j)[:, None] * ramp(xs, i)[None])[..., None]
            total[y:y + CPLIR_SIZE, x:x + CPLIR_SIZE] += np.clip(tile, 0, 1) * m
            weights[y:y + CPLIR_SIZE, x:x + CPLIR_SIZE] += m
    return (np.round(total / weights * 255) / 255).astype(np.float32)  # app cũng lưu ảnh 8 bit


def detect(yolo, image, names):
    """[(tên lớp, điểm, x1, y1, x2, y2)] theo pixel của ảnh; ảnh phải vuông."""
    side = image.shape[0]
    assert image.shape[1] == side
    outputs, _ = yolo(cv2.resize(image, (YOLO_SIZE, YOLO_SIZE)))
    output = next(o for o in outputs if o.ndim == 2)
    if output.shape[0] < output.shape[1]:
        output = output.T
    classes, best = output[:, 4:84].argmax(1), output[:, 4:84].max(1)
    keep = best >= CONF
    boxes, classes, best = output[keep, :4], classes[keep], best[keep]
    half = boxes[:, 2:] / 2
    boxes = np.hstack([boxes[:, :2] - half, boxes[:, :2] + half]).clip(0, YOLO_SIZE)
    kept = []
    for k in np.argsort(-best, kind="stable"):
        if len(kept) == MAX_BOXES:
            break
        if all(classes[q] != classes[k] or iou(boxes[q], boxes[k]) <= NMS_IOU for q in kept):
            kept.append(k)
    return [(names[classes[k]], float(best[k]), *(boxes[k] * side / YOLO_SIZE).tolist()) for k in kept]


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def average_precision(truths, found, label, threshold):
    """truths/found: danh sách theo ảnh của (lớp, ...box) và (lớp, điểm, ...box)."""
    hits = []
    for gt, dets in zip(truths, found):
        free = [g[1:] for g in gt if g[0] == label]
        for d in sorted((d for d in dets if d[0] == label), key=lambda d: -d[1]):
            overlaps = [iou(d[2:], g) for g in free]
            hit = bool(overlaps) and max(overlaps) >= threshold
            if hit:
                free.pop(int(np.argmax(overlaps)))
            hits.append((d[1], hit))
    positives = sum(g[0] == label for gt in truths for g in gt)
    if not hits:
        return 0.0
    hit = np.array([h for _, h in sorted(hits, key=lambda h: -h[0])])
    tp = hit.cumsum()
    precision, recall = tp / np.arange(1, len(hit) + 1), tp / positives
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.arange(101) / 100 - 1e-12)
    return float(np.append(envelope, 0)[index].mean())


def mean_ap(truths, found):
    labels = sorted({g[0] for gt in truths for g in gt})
    table = {c: [average_precision(truths, found, c, t) for t in THRESHOLDS] for c in labels}
    values = np.array(list(table.values()))
    return dict(map50=round(float(values[:, 0].mean()), 4), map50_95=round(float(values.mean()), 4),
                ap50={c: round(v[0], 4) for c, v in table.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("output"))
    parser.add_argument("--out", type=Path, default=Path("real_results"))
    parser.add_argument("--overlap", type=int, default=0, help="32 = chế độ Ghép mượt của app")
    parser.add_argument("--psnr", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    cplir = Tflite(args.models / "cplir_256_fp32.tflite")
    suffix = f"_overlap{args.overlap}" if args.overlap else ""

    if args.psnr:
        rows = []
        for kind in KINDS:
            files = sorted((DATA / kind / "input").glob("*.jpg"), key=lambda p: int(p.stem))
            for i in range(args.psnr):
                path = files[i * len(files) // args.psnr]
                bad, clean = load(path), load(DATA / kind / "target" / path.name)
                rows.append(dict(kind=kind, file=path.name, before=round(psnr(bad, clean), 3),
                                 after=round(psnr(restore(cplir, bad, args.overlap), clean), 3)))
            part = [r for r in rows if r["kind"] == kind]
            print(kind, *(round(np.mean([r[k] for r in part]), 2) for k in ("before", "after")), flush=True)
        (args.out / f"psnr_tiled{suffix}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return

    from ultralytics import YOLO
    names = YOLO("yolo/yolov8n.pt").names
    images = json.loads(LABELS.read_text(encoding="utf-8"))["images"]
    truths = [[(o["label"], *o["box"]) for o in im["objects"]] for im in images]
    versions = {"before": [], "after": [], "clean": []}
    for im in images:
        file = im["name"].split("_")[1] + ".jpg"
        bad = load(DATA / im["weather"] / "input" / file)
        versions["before"].append(bad)
        versions["after"].append(restore(cplir, bad, args.overlap))
        versions["clean"].append(load(DATA / im["weather"] / "target" / file))

    report = {}
    for task, model in (("detect", "yolov8n_fp32.tflite"), ("segment", "yolov8n_seg_fp32.tflite")):
        yolo = Tflite(args.models / model)
        found = {v: [detect(yolo, im, names) for im in ims] for v, ims in versions.items()}
        report[task] = {}
        for kind in (*KINDS, "all"):
            part = [i for i, im in enumerate(images) if kind in (im["weather"], "all")]
            report[task][kind] = {v: mean_ap([truths[i] for i in part], [found[v][i] for i in part]) for v in found}
            print(task, kind, *(f"{v} {r['map50']:.4f}/{r['map50_95']:.4f}" for v, r in report[task][kind].items()),
                  flush=True)
        report[task]["detections"] = {
            v: {im["name"]: [(d[0], *(round(x, 4) for x in d[1:])) for d in f if d[1] >= 0.1] for im, f in zip(images, fs)}
            for v, fs in found.items()}
    (args.out / f"map{suffix}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
