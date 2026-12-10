"""Probe the MLX setup on Apple Silicon: versions, M5 Neural Accelerator (NAX) support, wheel platform tags,
device info, swap. Run it with the venv that runs mlx-lm:  .venv/bin/python check_mlx_env.py
Prints no user data."""
import glob
import os
import platform
import subprocess

import mlx.core as mx

print("macOS", platform.mac_ver()[0], "| mlx", mx.__version__)
try:
    import mlx_lm
    print("mlx_lm", mlx_lm.__version__)
except Exception as e:  # noqa: BLE001
    print("mlx_lm not importable:", e)

nax = getattr(mx.metal, "is_nax_available", None)
print("NAX (M5 GPU neural accelerators) available:", nax() if nax else "unknown (mlx < 0.32.5 has no probe)")

info_fn = getattr(mx, "device_info", None) or mx.metal.device_info
info = info_fn()
print({k: info.get(k) for k in ("device_name", "architecture", "memory_size", "max_recommended_working_set_size")})

site = os.path.dirname(os.path.dirname(mx.__file__))
for whl in sorted(glob.glob(os.path.join(site, "mlx*.dist-info", "WHEEL"))):
    tags = [line.split(":", 1)[1].strip() for line in open(whl) if line.startswith("Tag:")]
    print(os.path.basename(os.path.dirname(whl)), tags)

print("swap:", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip())
print(subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True).stdout.strip(),
      "(MacBook Air models are fanless: expect throttling on long runs)")
print("hints: an mlx-metal wheel tagged macosx_15_0 cannot use NAX on macOS 26.2+; "
      "prompt tok/s far below published runs on the same chip usually means swap pressure.")
