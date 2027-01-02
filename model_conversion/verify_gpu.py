"""Chạy các file TFLite trên GPU của PC (LiteRT WebGPU, FP32) và so kết quả với CPU.

Dùng để kiểm mô hình có chạy trọn trên GPU và ra đúng số hay không khi chưa có điện thoại. Đây không phải GPU delegate
của Android nên không thay cho việc đo trên máy thật. Trên Windows cần dxcompiler.dll; Edge và Chrome có sẵn file này,
ví dụ --dxc-dir "C:/Program Files (x86)/Microsoft/Edge/Application/<phiên bản>".
"""

import argparse
import ctypes
import time
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="*", default=sorted(Path("output").glob("*.tflite")))
    parser.add_argument("--dxc-dir", type=Path)
    parser.add_argument("--image", type=Path, default=Path("../CplirApp/app/src/main/assets/samples/snow_dog.jpg"))
    args = parser.parse_args()
    if args.dxc_dir:
        ctypes.WinDLL(str(args.dxc_dir / "dxcompiler.dll"))

    from ai_edge_litert.compiled_model import CompiledModel
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_litert.options import GpuOptions, Options

    photo = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    for path in args.models:
        cpu = Interpreter(str(path), num_threads=4)
        cpu.allocate_tensors()
        size = int(cpu.get_input_details()[0]["shape"][1])
        x = cv2.resize(photo, (size, size))[None].astype(np.float32) / 255
        cpu.set_tensor(cpu.get_input_details()[0]["index"], x)
        cpu.invoke()
        expected = [cpu.get_tensor(d["index"]) for d in cpu.get_output_details()]

        gpu = CompiledModel.from_file(str(path), options=Options(
            hardware_accelerators=HardwareAccelerator.GPU, gpu_options=GpuOptions(enforce_f32=True)))
        inputs, outputs = gpu.create_input_buffers(0), gpu.create_output_buffers(0)
        inputs[0].write(x)
        times = []
        for _ in range(4):
            start = time.perf_counter()
            gpu.run_by_index(0, inputs, outputs)
            actual = [np.asarray(b.read(e.size, np.float32)).reshape(e.shape) for b, e in zip(outputs, expected)]
            times.append((time.perf_counter() - start) * 1000)
        errors = ", ".join(f"{np.abs(a - e).max():.1e}" for a, e in zip(actual, expected))
        print(f"[GPU] {path.name}: chạy trọn trên GPU = {gpu.is_fully_accelerated()}, "
              f"{np.median(times[1:]):.0f} ms, lệch CPU tối đa = {errors}", flush=True)


if __name__ == "__main__":
    main()
