import platform
import sys
import time

import torch

print(f"Python      : {sys.version.split()[0]}")
print(f"OS          : {platform.platform()}  ({platform.machine()})")
print(f"PyTorch     : {torch.__version__}")
print(f"MPS compiled: {torch.backends.mps.is_built()}")
print(f"MPS avail.  : {torch.backends.mps.is_available()}")

if not torch.backends.mps.is_available():
    sys.exit("MPS unavailable, verify that Python runs with arm64 and not Roseta")

device = torch.device("mps")

x = torch.randn(256, 256)
err = ((x.to(device) @ x.to(device)).cpu() - x @ x).abs().max().item()
print(f"Gap MPS vs CPU : {err:.2e}")

n = 4096
for dtype in (torch.float32, torch.bfloat16):
    try:
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        _ = a @ b                      #
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            _ = a @ b
        torch.mps.synchronize()       
        dt = (time.perf_counter() - t0) / 10
        print(f"matmul {str(dtype):15s}: {dt * 1000:6.1f} ms  (~{2 * n**3 / dt / 1e12:.1f} TFLOPS)")
    except Exception as e:
        print(f"matmul {str(dtype):15s}: non supporté ({e})")