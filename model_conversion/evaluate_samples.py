"""Tạo ảnh mẫu thời tiết xấu TỔNG HỢP rồi chạy cplir_256_fp32.tflite + YOLOv8n để đánh giá.

Ảnh nền là bus.jpg đi kèm gói ultralytics. Vì ảnh nhiễu được tổng hợp từ ảnh sạch nên tính được PSNR
trước/sau khôi phục. Kết quả trên ảnh tổng hợp KHÔNG thay cho kết quả trên ảnh thời tiết thật.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from export_cplir_tflite import _create_interpreter

CPLIR_SIZE, YOLO_SIZE, CONF, IOU = 256, 640, 0.25, 0.45


def add_fog(image, rng):
    h, w = image.shape[:2]
    depth = np.linspace(1.0, 0.35, h, dtype=np.float32)[:, None, None]  # phía trên ảnh ở xa hơn
    transmission = np.exp(-1.5 * depth)
    return image * transmission + 0.85 * (1 - transmission)


def add_rain(image, rng):
    h, w = image.shape[:2]
    drops = (rng.random((h, w)) > 0.996).astype(np.float32)
    length = 31
    kernel = np.zeros((length, length), np.float32)
    cv2.line(kernel, (length // 2 + 5, 0), (length // 2 - 5, length - 1), 1.0, 1)
    streaks = np.clip(cv2.filter2D(drops, -1, kernel), 0, 1)[..., None]
    streaks = cv2.GaussianBlur(streaks, (3, 3), 0)[..., None]
    return image * 0.85 + 0.05 + 0.45 * streaks


def add_snow(image, rng):
    h, w = image.shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range(1400):
        center = (int(rng.integers(w)), int(rng.integers(h)))
        cv2.circle(layer, center, int(rng.integers(1, 6)), float(rng.uniform(0.6, 1.0)), -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (5, 5), 0)[..., None]
    base = image * 0.85 + 0.1
    return base * (1 - layer) + layer


class Tflite:
    def __init__(self, path):
        self.interp = _create_interpreter(str(path))
        self.interp.allocate_tensors()

    def __call__(self, x):
        self.interp.set_tensor(self.interp.get_input_details()[0]["index"], x[None].astype(np.float32))
        start = time.perf_counter()
        self.interp.invoke()
        elapsed = (time.perf_counter() - start) * 1000
        return [self.interp.get_tensor(d["index"])[0] for d in self.interp.get_output_details()], elapsed


def detect(yolo, image):
    """Cùng quy trình với app: letterbox 640, ngưỡng 0.25, NMS theo lớp 0.45."""
    h, w = image.shape[:2]
    scale = YOLO_SIZE / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114 / 255, np.float32)
    x0, y0 = (YOLO_SIZE - nw) // 2, (YOLO_SIZE - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(image, (nw, nh))
    (output, *_), _ = yolo(canvas)
    if output.shape[0] < output.shape[1]:
        output = output.T
    scores = output[:, 4:84]
    classes, best = scores.argmax(1), scores.max(1)
    keep = best > CONF
    boxes, classes, best = output[keep, :4].copy(), classes[keep], best[keep]
    boxes[:, :2] -= boxes[:, 2:] / 2
    result = []
    for c in np.unique(classes):
        index = np.where(classes == c)[0]
        for k in np.array(cv2.dnn.NMSBoxes(boxes[index].tolist(), best[index].tolist(), CONF, IOU)).flatten():
            result.append((int(c), float(best[index[k]])))
    return sorted(result, key=lambda r: -r[1])


def psnr(a, b):
    return 10 * math.log10(1 / max(float(np.mean((a - b) ** 2)), 1e-12))


def main():
    import ultralytics

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("output"))
    parser.add_argument("--samples", type=Path, default=Path("samples"))
    args = parser.parse_args()
    args.samples.mkdir(exist_ok=True)

    source = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    clean = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    names = {0: "person", 5: "bus"}
    cplir, yolo = Tflite(args.models / "cplir_256_fp32.tflite"), Tflite(args.models / "yolov8n_fp32.tflite")

    small = lambda im: cv2.resize(im, (CPLIR_SIZE, CPLIR_SIZE), interpolation=cv2.INTER_AREA)
    back = lambda im: cv2.resize(im, (clean.shape[1], clean.shape[0]))
    describe = lambda found: [f"{names.get(c, c)} {s:.2f}" for c, s in found]
    print("clean@256 :", describe(detect(yolo, back(small(clean)))))

    report, rows = {}, []
    for name, degrade in {"fog": add_fog, "rain": add_rain, "snow": add_snow}.items():
        bad = np.clip(degrade(clean, np.random.default_rng(22)), 0, 1).astype(np.float32)
        path = args.samples / f"{name}_synthetic.jpg"
        cv2.imwrite(str(path), cv2.cvtColor((bad * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        x = small(bad)
        (restored, *_), ms = cplir(x)
        before, after = detect(yolo, back(x)), detect(yolo, back(restored))
        report[name] = dict(
            psnr_before=round(psnr(x, small(clean)), 2), psnr_after=round(psnr(restored, small(clean)), 2),
            cplir_ms_pc=round(ms), yolo_before=describe(before), yolo_after=describe(after))
        print(name, json.dumps(report[name], indent=2))
        rows.append(np.hstack([x, restored, small(clean)]))
    grid = (np.vstack(rows) * 255).round().astype(np.uint8)
    cv2.imwrite(str(args.samples / "comparison_degraded_restored_clean.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    (args.samples / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
