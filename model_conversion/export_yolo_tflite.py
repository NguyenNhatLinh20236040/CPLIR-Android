"""Export YOLOv8n Detection/Segmentation (.pt) -> TFLite FP32 (NHWC 1x640x640x3, RGB [0, 1]) và so với PyTorch.

Duyệt các lớp của mô hình ultralytics đã fuse và dựng lại bằng TensorFlow, vì trên Windows không có
litert-torch và onnx2tf không chuyển được phần giải mã box của YOLOv8.

Đầu ra: boxes [1, 8400, 84|116] = cx, cy, w, h (pixel) + 80 điểm lớp (đã sigmoid) + 32 hệ số mask;
bản Segmentation có thêm prototypes [1, 160, 160, 32].
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from ultralytics import YOLO

from cplir_tf import split_channels
from export_cplir_tflite import _create_interpreter

SIZE = 640
MODELS = {"yolov8n.pt": "yolov8n_fp32.tflite", "yolov8n-seg.pt": "yolov8n_seg_fp32.tflite"}
TOLERANCE = {"boxes_px": 0.05, "scores": 1e-3, "masks": 1e-2}


def conv2d(layer, x):
    if layer.groups != 1 or layer.dilation != (1, 1):
        raise NotImplementedError(f"Conv chưa hỗ trợ: {layer}")
    ph, pw = layer.padding
    x = tf.nn.conv2d(x, layer.weight.detach().numpy().transpose(2, 3, 1, 0), layer.stride,
                     [[0, 0], [ph, ph], [pw, pw], [0, 0]])
    return x if layer.bias is None else x + layer.bias.detach().numpy()


def conv_transpose(layer, x):  # Proto.upsample: kernel 2, stride 2, padding 0
    _, h, w, _ = x.shape
    kernel = layer.weight.detach().numpy().transpose(2, 3, 1, 0)  # (in, out, h, w) -> (h, w, out, in)
    shape = (1, h * layer.stride[0], w * layer.stride[1], kernel.shape[2])
    return tf.nn.conv2d_transpose(x, kernel, shape, layer.stride, "VALID") + layer.bias.detach().numpy()


def bottleneck(layer, x):
    y = run(layer.cv2, run(layer.cv1, x))
    return x + y if layer.add else y


def c2f(layer, x):
    parts = split_channels(run(layer.cv1, x), 2)
    for child in layer.m:
        parts.append(run(child, parts[-1]))
    return run(layer.cv2, tf.concat(parts, -1))


def sppf(layer, x):
    parts = [run(layer.cv1, x)]
    for _ in range(3):
        parts.append(tf.nn.max_pool2d(parts[-1], layer.m.kernel_size, 1, "SAME"))
    return run(layer.cv2, tf.concat(parts, -1))


def upsample(layer, x):
    _, h, w, _ = x.shape
    return tf.compat.v1.image.resize_nearest_neighbor(x, (h * 2, w * 2))


def detect(layer, features):
    boxes, scores = [], []
    for i, x in enumerate(features):
        _, h, w, _ = x.shape
        stride = float(layer.stride[i])
        # Giữ batch = 1 vì GPU delegate không nhận tensor có batch khác; conv 1x1 tính kỳ vọng của phân phối.
        distribution = tf.nn.softmax(tf.reshape(run(layer.cv2[i], x), (1, h * w, 4, layer.reg_max)))
        bins = np.arange(layer.reg_max, dtype=np.float32).reshape(1, 1, layer.reg_max, 1)
        distances = tf.nn.conv2d(distribution, bins, 1, "VALID")
        left_top, right_bottom = split_channels(tf.reshape(distances, (1, h * w, 4)), 2)
        gy, gx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
        anchors = np.stack([gx, gy], -1).reshape(1, h * w, 2).astype(np.float32)
        center = anchors + (right_bottom - left_top) * 0.5
        boxes.append(tf.concat([center, left_top + right_bottom], -1) * stride)
        scores.append(tf.sigmoid(tf.reshape(run(layer.cv3[i], x), (1, h * w, layer.nc))))
    return tf.concat([tf.concat(boxes, 1), tf.concat(scores, 1)], -1)


def segment(layer, features):
    proto = layer.proto
    prototypes = run(proto.cv3, run(proto.cv2, conv_transpose(proto.upsample, run(proto.cv1, features[0]))))
    masks = [tf.reshape(run(layer.cv4[i], x), (1, -1, layer.nm)) for i, x in enumerate(features)]
    return tf.concat([detect(layer, features), tf.concat(masks, 1)], -1), prototypes


def sequential(layer, x):
    for child in layer:
        x = run(child, x)
    return x


HANDLERS = {
    "Conv": lambda layer, x: tf.nn.silu(conv2d(layer.conv, x)),
    "Conv2d": conv2d,
    "Sequential": sequential,
    "Bottleneck": bottleneck,
    "C2f": c2f,
    "SPPF": sppf,
    "Upsample": upsample,
    "Concat": lambda layer, x: tf.concat(x, -1),
    "Detect": detect,
    "Segment": segment,
}


def run(layer, x):
    return HANDLERS[type(layer).__name__](layer, x)


def convert(model, tflite_path):
    @tf.function(input_signature=[tf.TensorSpec((1, SIZE, SIZE, 3), tf.float32, name="images")])
    def forward(x):
        outputs = []
        for layer in model.model:
            if isinstance(layer.f, int):
                x = run(layer, x if layer.f == -1 else outputs[layer.f])
            else:
                x = run(layer, [x if j == -1 else outputs[j] for j in layer.f])
            outputs.append(x)
        return x

    converter = tf.lite.TFLiteConverter.from_concrete_functions([forward.get_concrete_function()])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_path.write_bytes(converter.convert())


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from tensors(v)


def verify(model, tflite_path, image):
    with torch.no_grad():
        found = list(tensors(model(torch.from_numpy(image.transpose(2, 0, 1)[None].copy()))))
    expected = next(t for t in found if t.ndim == 3 and t.shape[1] in (84, 116) and t.shape[2] == 8400)
    expected = expected.numpy().transpose(0, 2, 1)
    prototypes = next((t for t in found if tuple(t.shape) == (1, 32, 160, 160)), None)

    interp = _create_interpreter(str(tflite_path))
    interp.allocate_tensors()
    interp.set_tensor(interp.get_input_details()[0]["index"], image[None])
    interp.invoke()
    actual = {len(d["shape"]): interp.get_tensor(d["index"]) for d in interp.get_output_details()}

    errors = {
        "boxes_px": np.abs(actual[3][..., :4] - expected[..., :4]).max(),
        "scores": np.abs(actual[3][..., 4:84] - expected[..., 4:84]).max(),
    }
    if expected.shape[-1] == 116:
        errors["masks"] = max(np.abs(actual[3][..., 84:] - expected[..., 84:]).max(),
                              np.abs(actual[4] - prototypes.numpy().transpose(0, 2, 3, 1)).max())
    ops = sorted({op["op_name"] for op in interp._get_ops_details()})
    print(f"[VERIFY] {tflite_path.name} ({tflite_path.stat().st_size / 1e6:.2f} MB):",
          ", ".join(f"{k} max diff = {v:.2e}" for k, v in errors.items()), f"| best score = {expected[..., 4:84].max():.3f}")
    print(f"[OPS] {', '.join(ops)}")
    return all(v <= TOLERANCE[k] for k, v in errors.items())


def main():
    import cv2
    import ultralytics

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, default=Path("yolo"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    photo = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    image = cv2.resize(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), (SIZE, SIZE)).astype(np.float32) / 255

    ok = True
    for weights, tflite_name in MODELS.items():
        model = YOLO(args.weights_dir / weights).model.float().fuse().eval()
        convert(model, args.output_dir / tflite_name)
        ok &= verify(model, args.output_dir / tflite_name, image)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
