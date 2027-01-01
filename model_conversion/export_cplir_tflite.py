"""Export CPLIR (.pth) -> TFLite FP32 (1x256x256x3) via LiteRT-Torch (Linux/macOS),
a native TensorFlow port (cplir_tf.py, works on Windows) or ONNX->onnx2tf (needs ~30 GB of memory).

Also verifies numerical equivalence between PyTorch and TFLite and prints all
TFLite operators to anticipate Android GPU Delegate / Hybrid fallback behavior.
"""

import argparse
import glob
import inspect
import math
import os
import shutil
import subprocess
import sys
import numpy as np
import torch

from cplir_standalone import CPLIR, CPLIR_NHWC


CPLIR_WEATHERBENCH_GDRIVE_ID = "1XOwUCThKIKLov2FYWtyUA0AIB3rO7E_m"


def download_checkpoint(output_path: str, file_id: str = CPLIR_WEATHERBENCH_GDRIVE_ID) -> None:
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1_000_000:
        print(f"[INFO] Checkpoint already exists: {output_path} ({os.path.getsize(output_path) / 1e6:.2f} MB)")
        return
    import gdown

    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[INFO] Downloading checkpoint to {output_path} ...")
    gdown.download(url, output_path, quiet=False)


def extract_state_dict(ckpt_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                print(f"[INFO] Loaded checkpoint sub-dict '{key}'")
                ckpt = ckpt[key]
                break
    cleaned = {}
    for k, v in ckpt.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        cleaned[k] = v
    return cleaned


def load_cplir_from_checkpoint(ckpt_path: str, clamp_output: bool = True) -> CPLIR:
    state_dict = extract_state_dict(ckpt_path)

    has_decoder = any(k.startswith("prompt1.") for k in state_dict.keys())
    prompt_len = 5
    if has_decoder and "prompt1.prompt_param" in state_dict:
        prompt_len = int(state_dict["prompt1.prompt_param"].shape[1])

    print(f"[INFO] Detected decoder={has_decoder}, prompt_len={prompt_len}")
    model = CPLIR(decoder=has_decoder, prompt_len=prompt_len, num_expert=1, clamp_output=clamp_output)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[INFO] Missing keys ({len(missing)}): {missing[:10]}")
    print(f"[INFO] Unexpected keys ({len(unexpected)}): {unexpected[:10]}")
    if missing:
        raise RuntimeError(f"Checkpoint is missing model weights: {missing}")

    model.eval()
    return model


def convert_with_litert_torch(model: CPLIR, tflite_out: str, img_size: int = 256) -> None:
    import litert_torch

    nhwc_model = CPLIR_NHWC(model).eval()
    sample_inputs = (torch.rand(1, img_size, img_size, 3, dtype=torch.float32),)
    print(f"[INFO] Converting directly with litert_torch (NHWC 1x{img_size}x{img_size}x3 FP32)...")
    with torch.no_grad():
        edge_model = litert_torch.convert(nhwc_model, sample_inputs)
    edge_model.export(tflite_out)
    print(f"[INFO] TFLite FP32 saved via litert_torch: {tflite_out} ({os.path.getsize(tflite_out) / 1e6:.2f} MB)")


def convert_with_tensorflow(model: CPLIR, tflite_out: str, img_size: int = 256) -> None:
    import cplir_tf

    print(f"[INFO] Converting with the native NHWC TensorFlow port (1x{img_size}x{img_size}x3 FP32)...")
    cplir_tf.convert(model.state_dict(), tflite_out, img_size)
    print(f"[INFO] TFLite FP32 saved via cplir_tf: {tflite_out} ({os.path.getsize(tflite_out) / 1e6:.2f} MB)")


def export_onnx(model: CPLIR, onnx_path: str, img_size: int = 256) -> None:
    dummy = torch.rand(1, 3, img_size, img_size, dtype=torch.float32)
    print(f"[INFO] Exporting ONNX to {onnx_path} (input 1x3x{img_size}x{img_size}, opset=17)...")
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["restored_image"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(model, dummy, onnx_path, **export_kwargs)
    print(f"[INFO] ONNX saved: {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.2f} MB)")


def write_onnx2tf_probe_images(directory: str) -> None:
    """onnx2tf probes tensor layouts with 20 sample images it downloads, but that download is unreliable.

    It prefers a file of this name in its working directory, so provide smooth random images locally.
    """
    path = os.path.join(directory, "calibration_image_sample_data_20x128x128x3_float32.npy")
    if os.path.exists(path):
        return
    coarse = torch.from_numpy(np.random.default_rng(0).random((20, 3, 16, 16), dtype=np.float32))
    images = torch.nn.functional.interpolate(coarse, (128, 128), mode="bilinear", align_corners=False)
    np.save(path, images.permute(0, 2, 3, 1).contiguous().numpy())


def convert_onnx_to_tflite_fp32(onnx_path: str, saved_model_dir: str, tflite_out: str, img_size: int = 256) -> None:
    import tensorflow as tf

    onnx_path, saved_model_dir = os.path.abspath(onnx_path), os.path.abspath(saved_model_dir)
    os.makedirs(saved_model_dir, exist_ok=True)
    work_dir = os.path.dirname(saved_model_dir)
    write_onnx2tf_probe_images(work_dir)
    cmd = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        onnx_path,
        "-o",
        saved_model_dir,
        "-ois",
        f"input_image:1,3,{img_size},{img_size}",
        "-nuo",
        "--non_verbose",
    ]
    print("[INFO] Running onnx2tf:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=work_dir)

    print(f"[INFO] Converting SavedModel -> TFLite FP32: {tflite_out}")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_model = converter.convert()
    with open(tflite_out, "wb") as f:
        f.write(tflite_model)
    print(f"[INFO] TFLite FP32 saved via onnx2tf+TFLiteConverter: {tflite_out} ({len(tflite_model) / 1e6:.2f} MB)")


def _create_interpreter(tflite_path: str):
    try:
        from ai_edge_litert.interpreter import Interpreter
        print("[INFO] Using ai_edge_litert.interpreter.Interpreter")
        return Interpreter(model_path=tflite_path, num_threads=4)
    except ImportError:
        import tensorflow as tf
        print("[INFO] Using tf.lite.Interpreter")
        return tf.lite.Interpreter(model_path=tflite_path, num_threads=4)


def verify_tflite(model: CPLIR, tflite_path: str, img_size: int = 256) -> None:
    interp = _create_interpreter(tflite_path)
    interp.allocate_tensors()

    input_details = interp.get_input_details()
    output_details = interp.get_output_details()
    print(f"[INFO] Input count={len(input_details)}, Output count={len(output_details)}")
    print("[INFO] TFLite Input [0]:", input_details[0]["shape"], input_details[0]["dtype"])
    print("[INFO] TFLite Output[0]:", output_details[0]["shape"], output_details[0]["dtype"])

    np.random.seed(42)
    sample_nchw = np.random.rand(1, 3, img_size, img_size).astype(np.float32)

    with torch.no_grad():
        pt_out = model(torch.from_numpy(sample_nchw)).cpu().numpy()

    in_shape = tuple(input_details[0]["shape"])
    if in_shape == (1, img_size, img_size, 3):
        sample_tflite = np.transpose(sample_nchw, (0, 2, 3, 1))
    elif in_shape == (1, 3, img_size, img_size):
        sample_tflite = sample_nchw
    else:
        raise ValueError(f"Unexpected TFLite input shape: {in_shape}")

    interp.set_tensor(input_details[0]["index"], sample_tflite)
    interp.invoke()
    tfl_out = interp.get_tensor(output_details[0]["index"])
    if tuple(tfl_out.shape) == (1, img_size, img_size, 3):
        tfl_out = np.transpose(tfl_out, (0, 3, 1, 2))

    diff = np.abs(pt_out - tfl_out)
    mse = float(np.mean((pt_out - tfl_out) ** 2))
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    print(f"[VERIFY] Max Abs Diff : {diff.max():.6f}")
    print(f"[VERIFY] Mean Abs Diff: {diff.mean():.6f}")
    print(f"[VERIFY] Parity PSNR  : {psnr:.2f} dB")

    try:
        ops = sorted({op["op_name"] for op in interp._get_ops_details()})
        print(f"[OPS] Unique TFLite ops ({len(ops)}): {', '.join(ops)}")
        gpu_risky = [
            op
            for op in ops
            if op in {"TOP_K_V2", "ONE_HOT", "GATHER", "GATHER_ND", "SCATTER_ND", "SPACE_TO_DEPTH", "DEPTH_TO_SPACE"}
        ]
        if gpu_risky:
            print(f"[OPS] Ops that may trigger partial CPU fallback on Android GPU Delegate: {gpu_risky}")
    except Exception as exc:
        print("[OPS] Could not inspect ops:", exc)


def main():
    parser = argparse.ArgumentParser(description="Convert CPLIR .pth to TFLite FP32 (256x256)")
    parser.add_argument("--checkpoint", default="CPLIR_Weatherbench.pth", help="Path to .pth checkpoint")
    parser.add_argument("--download", action="store_true", help="Download CPLIR_Weatherbench.pth from Google Drive")
    parser.add_argument("--backend", choices=["auto", "litert", "tf", "onnx2tf"], default="auto", help="Conversion backend")
    parser.add_argument("--onnx", default="cplir_256_fp32.onnx", help="Intermediate ONNX output path (onnx2tf)")
    parser.add_argument("--saved-model-dir", default="saved_model_cplir", help="Intermediate TF SavedModel dir")
    parser.add_argument("--tflite", default="cplir_256_fp32.tflite", help="Final TFLite FP32 output path")
    parser.add_argument("--img-size", type=int, default=256, help="Square input size (default: 256)")
    args = parser.parse_args()

    if args.download:
        download_checkpoint(args.checkpoint)

    model = load_cplir_from_checkpoint(args.checkpoint, clamp_output=True)

    if args.backend in ("auto", "litert"):
        try:
            convert_with_litert_torch(model, args.tflite, img_size=args.img_size)
            verify_tflite(model, args.tflite, img_size=args.img_size)
            return
        except Exception as exc:
            if args.backend == "litert":
                raise
            print(f"[WARN] litert_torch failed ({exc}), falling back to the TensorFlow port...")

    if args.backend in ("auto", "tf"):
        convert_with_tensorflow(model, args.tflite, img_size=args.img_size)
        verify_tflite(model, args.tflite, img_size=args.img_size)
        return

    # Only on request: onnx2tf needs about 30 GB of memory for CPLIR.
    export_onnx(model, args.onnx, img_size=args.img_size)
    convert_onnx_to_tflite_fp32(args.onnx, args.saved_model_dir, args.tflite, img_size=args.img_size)
    verify_tflite(model, args.tflite, img_size=args.img_size)


if __name__ == "__main__":
    main()
