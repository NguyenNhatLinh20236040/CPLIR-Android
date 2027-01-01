"""Đo YOLOv8n trước/sau CPLIR trên các ảnh WeatherBench mà nhãn YOLO ở ảnh sạch đã được kiểm bằng mắt là đúng.

Lý do: trên cả 600 ảnh, nhiều "vật thể" của ảnh sạch là YOLO nhận sai (cửa kính thành refrigerator...), nên số đếm trong
weatherbench.json không phản ánh chất lượng nhận diện. Danh sách dưới đây được chọn từ ảnh sạch, không theo kết quả khôi phục.
bicycle/motorcycle được coi là một nhóm (xe chụp cận, YOLO hay lẫn), car/truck/bus là một nhóm.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_real import Tflite, detect, iou, load, psnr, shrink

TWO_WHEEL, VEHICLE, BENCH, PLANT = {1, 3}, {2, 5, 7}, {13}, {58}
SUBSET = {
    "haze": {**dict.fromkeys((2, 3, 5, 6, 81, 83, 84, 87, 88, 108, 177, 179, 183), TWO_WHEEL),
             **dict.fromkeys((61, 96), VEHICLE)},
    "rain": dict.fromkeys((269, 270, 271, 272), PLANT),
    "snow": {**dict.fromkeys((426, 427, 428, 430, 431, 432, 433, 519), TWO_WHEEL),
             **dict.fromkeys((464, 466), VEHICLE),
             **dict.fromkeys((407, 409, 410, 411, 415, 416, 447, 450, 452, 509, 514), BENCH)},
}


def best_score(found, group, box):
    """Điểm cao nhất của vật thể đúng nhóm và trùng vị trí (IoU >= 0,5), 0 nếu không có."""
    return max((d[1] for d in found if d[0] in group and iou(d, box) >= 0.5), default=0.0)


def main():
    root, out = Path("data/weatherbench_test"), Path("real_results")
    cplir, yolo = Tflite(Path("output/cplir_256_fp32.tflite")), Tflite(Path("output/yolov8n_fp32.tflite"))
    rows = []
    for kind, items in SUBSET.items():
        for number, group in items.items():
            name = f"{number:03d}.jpg"
            bad, clean = shrink(load(root / kind / "input" / name)), shrink(load(root / kind / "target" / name))
            restored = np.clip(cplir(bad)[0][0], 0, 1)
            box = max((d for d in detect(yolo, clean) if d[0] in group), key=lambda d: d[1])
            before, after = (best_score(detect(yolo, im), group, box) for im in (bad, restored))
            rows.append(dict(kind=kind, file=name, psnr_before=round(psnr(bad, clean), 1),
                             psnr_after=round(psnr(restored, clean), 1), clean=round(box[1], 2),
                             before=round(before, 2), after=round(after, 2)))
            print(rows[-1], flush=True)
    summary = {k: dict(images=len(p), found_before=sum(r["before"] > 0 for r in p), found_after=sum(r["after"] > 0 for r in p))
               for k in SUBSET for p in [[r for r in rows if r["kind"] == k]]}
    (out / "verified_subset.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
