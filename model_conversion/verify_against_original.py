"""So sánh cplir_standalone.CPLIR với kiến trúc gốc (../cplir_arch.py) trên cùng checkpoint.

Chạy: python verify_against_original.py --checkpoint checkpoints/CPLIR_Weatherbench.pth
"""

import argparse
import importlib.util
import logging
import sys
import types
from pathlib import Path

import torch

from export_cplir_tflite import load_cplir_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent


def load_original_class():
    """Nạp file gốc với các module basicsr/torchvision giả, vì phần suy luận không dùng tới chúng."""
    class Registry:
        def register(self):
            return lambda cls: cls

    stubs = {name: types.ModuleType(name) for name in (
        "basicsr", "basicsr.utils", "basicsr.utils.registry", "basicsr.archs", "torchvision")}
    stubs["basicsr.utils"].get_root_logger = logging.getLogger
    stubs["basicsr.utils.registry"].ARCH_REGISTRY = Registry()
    stubs["torchvision"].__version__ = "0.0"
    for name, module in stubs.items():
        sys.modules.setdefault(name, module)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("basicsr.archs.arch_util", ROOT / "cplir_ref" / "arch_util.py")
    return load("cplir_arch_original", ROOT / "cplir_arch.py").CPLIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/CPLIR_Weatherbench.pth")
    args = parser.parse_args()

    ours = load_cplir_from_checkpoint(args.checkpoint, clamp_output=False)
    original = load_original_class()(decoder=True).eval()
    original.load_state_dict(ours.state_dict(), strict=True)

    torch.manual_seed(0)
    worst = 0.0
    with torch.no_grad():
        for name, x in {
            "random": torch.rand(1, 3, 128, 128),
            "dark": torch.rand(1, 3, 128, 128) * 0.2,
            "bright": torch.rand(1, 3, 128, 128) * 0.2 + 0.8,
        }.items():
            diff = (original(x) - ours(x)).abs().max().item()
            worst = max(worst, diff)
            print(f"{name:7s} max abs diff = {diff:.2e}")
    print("PASS" if worst < 1e-4 else "FAIL", f"(worst = {worst:.2e})")
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main()
