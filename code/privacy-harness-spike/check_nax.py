"""Check whether this MLX build can use the M5 GPU neural accelerators (NAX)."""
import glob, os, platform
import mlx.core as mx

print("macOS", platform.mac_ver()[0], "| mlx", mx.__version__)
print("is_nax_available:", mx.metal.is_nax_available() if hasattr(mx.metal, "is_nax_available") else "n/a (no API)")
try:
    info = mx.metal.device_info()
    print({k: info[k] for k in info if k in ("architecture", "device_name", "memory_size", "max_recommended_working_set_size")})
except Exception as e:
    print("device_info error:", e)
for whl in glob.glob(os.path.join(os.path.dirname(mx.__file__), "..", "mlx*.dist-info", "WHEEL")):
    tags = [l.split(":", 1)[1].strip() for l in open(whl) if l.startswith("Tag:")]
    print(os.path.basename(os.path.dirname(whl)), tags)
